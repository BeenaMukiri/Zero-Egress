"""Business rules on the data read from a document's MRZ.

These run only on data whose check digits passed, so a failure here is about
the document itself (expired, holder under age, ...), not about OCR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from app.models.document import MRZFields
from app.models.verification import Finding, Outcome
from app.services.document_verification.countries import is_valid_code
from app.services.ocr.mrz import doc_type_valid

MAX_PLAUSIBLE_AGE = 120
# Passports are valid for at most 10 years; allow a little slack.
MAX_YEARS_TO_EXPIRY = 11
EXPIRES_SOON_DAYS = 30


@dataclass(frozen=True)
class Policy:
    min_age: int = 18
    # First letter of the MRZ document code: P passport; I, A, C identity cards.
    accepted_document_types: frozenset[str] = field(default_factory=lambda: frozenset({"P", "I", "A", "C"}))
    # Accept the fictional "UTO" state from ICAO specimens. Tests/demos only.
    allow_specimen: bool = False


def age_on(born: date, today: date) -> int:
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def _add_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 February
        return d.replace(year=d.year + years, day=28)


def check_document(mrz: MRZFields, *, today: date, policy: Policy) -> list[Finding]:
    findings: list[Finding] = []

    def add(code: str, outcome: Outcome, message: str) -> None:
        findings.append(Finding(code=code, outcome=outcome, message=message))

    # --- Document type and issuer ---
    doc_letter = mrz.document_type[:1]
    if not doc_type_valid(mrz.format, mrz.document_type):
        # Not a code this MRZ format can have (e.g. "O" read for "P" on a
        # low-resolution scan). The code has no check digit, so this is an OCR
        # misread, not evidence of a wrong document: don't reject on it.
        add("document_type_unreadable", Outcome.review,
            f"Document type '{mrz.document_type}' is not valid for a {mrz.format} document; likely misread")
    elif doc_letter not in policy.accepted_document_types:
        add("document_type_not_accepted", Outcome.rejected,
            f"Document type '{mrz.document_type}' is not accepted")

    # Country codes aren't covered by check digits, so an unknown code may be
    # a misread: send to review rather than reject.
    if not is_valid_code(mrz.issuing_country, allow_specimen=policy.allow_specimen):
        add("issuing_country_unknown", Outcome.review,
            f"Issuing country code '{mrz.issuing_country}' is not a known ICAO code")
    if not is_valid_code(mrz.nationality, allow_specimen=policy.allow_specimen):
        add("nationality_unknown", Outcome.review,
            f"Nationality code '{mrz.nationality}' is not a known ICAO code")

    # --- Dates ---
    dob, expiry = mrz.date_of_birth, mrz.expiry_date
    if dob is not None:
        if dob > today:
            add("birth_date_in_future", Outcome.rejected, "Date of birth is in the future")
        else:
            age = age_on(dob, today)
            if age < policy.min_age:
                add("under_minimum_age", Outcome.rejected,
                    f"Holder is {age}; the minimum age is {policy.min_age}")
            elif age > MAX_PLAUSIBLE_AGE:
                add("implausible_age", Outcome.review, f"Holder would be {age} years old")

    if expiry is not None:
        if expiry < today:
            add("expired", Outcome.rejected, f"Document expired on {expiry.isoformat()}")
        elif (expiry - today).days <= EXPIRES_SOON_DAYS:
            add("expires_soon", Outcome.info, f"Document expires on {expiry.isoformat()}")
        if expiry > _add_years(today, MAX_YEARS_TO_EXPIRY):
            add("expiry_too_far", Outcome.review,
                f"Expiry {expiry.isoformat()} is more than {MAX_YEARS_TO_EXPIRY} years away")

    if dob is not None and expiry is not None and expiry <= dob:
        add("expiry_before_birth", Outcome.rejected, "Expiry date is before the date of birth")

    # --- How the data was read ---
    if mrz.repairs:
        add("mrz_repaired", Outcome.review,
            f"{mrz.repairs} MRZ character(s) had to be corrected to pass the check digits")

    return findings
