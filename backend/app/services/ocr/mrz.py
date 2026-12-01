"""Machine Readable Zone (MRZ) parsing and validation, per ICAO Doc 9303.

Supported formats:
  - TD3: passports, 2 lines x 44 characters
  - TD1: ID cards, 3 lines x 30 characters

Pure Python, no OCR dependency: takes text (already read by an OCR engine),
finds the MRZ lines, fixes common OCR confusions, parses the fields and
verifies the check digits. The check digits are what make the MRZ useful for
KYC: an edited or misread field almost always fails its check.

Known limitation: TD1 "long" document numbers (more than 9 characters, which
overflow into the optional data field) are not yet handled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

TD3_LINE_LEN = 44
TD1_LINE_LEN = 30
_LINE_LEN_TOLERANCE = 2
_MRZ_CHARS = re.compile(r"^[A-Z0-9<]+$")

# OCR commonly confuses these characters. Applied only to positions whose
# expected character class is known (digits vs letters).
_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                           "Z": "2", "S": "5", "B": "8", "G": "6"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"})


class MRZParseError(ValueError):
    """The text could not be parsed as an MRZ."""


@dataclass
class MRZData:
    format: str  # "TD3" or "TD1"
    document_type: str
    issuing_country: str
    surname: str
    given_names: str
    document_number: str
    nationality: str
    date_of_birth: date | None
    sex: str  # "M", "F" or "X" (unspecified)
    expiry_date: date | None
    optional_data: str
    checks: dict[str, bool] = field(default_factory=dict)
    raw_lines: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when every check digit matches and both dates are real dates."""
        return (
            all(self.checks.values())
            and self.date_of_birth is not None
            and self.expiry_date is not None
        )


# --------------------------------------------------------------------------- #
# Check digits
# --------------------------------------------------------------------------- #

def _char_value(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    if ch == "<":
        return 0
    raise MRZParseError(f"Invalid MRZ character: {ch!r}")


def compute_check_digit(data: str) -> int:
    """ICAO 9303 check digit: weights 7, 3, 1 repeating, sum mod 10."""
    weights = (7, 3, 1)
    return sum(_char_value(c) * weights[i % 3] for i, c in enumerate(data)) % 10


def _check(data: str, check_char: str) -> bool:
    # A filler '<' is allowed as the check digit of an empty optional field.
    if check_char == "<":
        return set(data) <= {"<"}
    return check_char.isdigit() and compute_check_digit(data) == int(check_char)


# --------------------------------------------------------------------------- #
# Cleaning and locating MRZ lines in OCR output
# --------------------------------------------------------------------------- #

def clean_line(line: str) -> str:
    """Normalise one line of OCR output into MRZ characters."""
    line = line.upper().replace("«", "<<").replace("‹", "<")
    return re.sub(r"\s+", "", line)


def _fit_length(line: str, length: int) -> str:
    return line[:length] if len(line) >= length else line.ljust(length, "<")


def find_mrz_lines(text: str) -> tuple[str, list[str]] | None:
    """Find the MRZ in a block of OCR text.

    Returns ``(format, lines)`` with lines padded/trimmed to the exact length,
    or ``None`` if no MRZ-shaped block is present. TD3 is preferred over TD1.
    """
    candidates = [clean_line(l) for l in text.splitlines()]
    candidates = [l for l in candidates if l and _MRZ_CHARS.match(l)]

    def near(line: str, length: int) -> bool:
        return abs(len(line) - length) <= _LINE_LEN_TOLERANCE

    for i in range(len(candidates) - 1):
        a, b = candidates[i], candidates[i + 1]
        if near(a, TD3_LINE_LEN) and near(b, TD3_LINE_LEN):
            return "TD3", [_fit_length(a, TD3_LINE_LEN), _fit_length(b, TD3_LINE_LEN)]

    for i in range(len(candidates) - 2):
        block = candidates[i : i + 3]
        if all(near(l, TD1_LINE_LEN) for l in block):
            return "TD1", [_fit_length(l, TD1_LINE_LEN) for l in block]

    return None


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #

def _digits(s: str) -> str:
    return s.translate(_TO_DIGIT)


def _alpha(s: str) -> str:
    return s.translate(_TO_ALPHA)


def _strip_filler(s: str) -> str:
    return s.replace("<", " ").strip()


def _parse_names(field_: str) -> tuple[str, str]:
    field_ = _alpha(field_)
    surname, _, given = field_.partition("<<")
    return _strip_filler(surname), re.sub(r"\s+", " ", _strip_filler(given))


def _parse_date(yymmdd: str, *, is_birth: bool, today: date) -> date | None:
    if not yymmdd.isdigit() or len(yymmdd) != 6:
        return None
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    if is_birth:
        # A birth date can't be in the future, so a "future" year means 19xx.
        century = 2000 if 2000 + yy <= today.year else 1900
    else:
        century = 2000
    try:
        return date(century + yy, mm, dd)
    except ValueError:
        return None


def _parse_sex(ch: str) -> str:
    return ch if ch in ("M", "F") else "X"


# --------------------------------------------------------------------------- #
# Format parsers
# --------------------------------------------------------------------------- #

def _parse_td3(lines: list[str], today: date) -> MRZData:
    l1, l2 = lines
    doc_number = l2[0:9]
    doc_check = _digits(l2[9])
    nationality = _alpha(l2[10:13])
    dob = _digits(l2[13:19])
    dob_check = _digits(l2[19])
    sex = l2[20]
    expiry = _digits(l2[21:27])
    expiry_check = _digits(l2[27])
    optional = l2[28:42]
    optional_check = _digits(l2[42]) if l2[42] != "<" else "<"
    composite_check = _digits(l2[43])

    composite_data = doc_number + doc_check + dob + dob_check + expiry + expiry_check + optional + optional_check
    surname, given = _parse_names(l1[5:44])

    return MRZData(
        format="TD3",
        document_type=_strip_filler(l1[0:2]),
        issuing_country=_alpha(l1[2:5]).replace("<", ""),
        surname=surname,
        given_names=given,
        document_number=doc_number.replace("<", ""),
        nationality=nationality.replace("<", ""),
        date_of_birth=_parse_date(dob, is_birth=True, today=today),
        sex=_parse_sex(sex),
        expiry_date=_parse_date(expiry, is_birth=False, today=today),
        optional_data=optional.replace("<", ""),
        checks={
            "document_number": _check(doc_number, doc_check),
            "date_of_birth": _check(dob, dob_check),
            "expiry_date": _check(expiry, expiry_check),
            "optional_data": _check(optional, optional_check),
            "composite": _check(composite_data, composite_check),
        },
        raw_lines=[l1, l2],
    )


def _parse_td1(lines: list[str], today: date) -> MRZData:
    l1, l2, l3 = lines
    doc_number = l1[5:14]
    doc_check = _digits(l1[14])
    optional1 = l1[15:30]
    dob = _digits(l2[0:6])
    dob_check = _digits(l2[6])
    sex = l2[7]
    expiry = _digits(l2[8:14])
    expiry_check = _digits(l2[14])
    nationality = _alpha(l2[15:18])
    optional2 = l2[18:29]
    composite_check = _digits(l2[29])

    composite_data = (doc_number + doc_check + optional1
                      + dob + dob_check + expiry + expiry_check + optional2)
    surname, given = _parse_names(l3)

    return MRZData(
        format="TD1",
        document_type=_strip_filler(l1[0:2]),
        issuing_country=_alpha(l1[2:5]).replace("<", ""),
        surname=surname,
        given_names=given,
        document_number=doc_number.replace("<", ""),
        nationality=nationality.replace("<", ""),
        date_of_birth=_parse_date(dob, is_birth=True, today=today),
        sex=_parse_sex(sex),
        expiry_date=_parse_date(expiry, is_birth=False, today=today),
        optional_data=(optional1 + optional2).replace("<", ""),
        checks={
            "document_number": _check(doc_number, doc_check),
            "date_of_birth": _check(dob, dob_check),
            "expiry_date": _check(expiry, expiry_check),
            "composite": _check(composite_data, composite_check),
        },
        raw_lines=[l1, l2, l3],
    )


def parse_mrz(text: str, *, today: date | None = None) -> MRZData:
    """Find and parse an MRZ in OCR text. Raises ``MRZParseError`` if none is found."""
    found = find_mrz_lines(text)
    if found is None:
        raise MRZParseError("No MRZ found in text")
    fmt, lines = found
    today = today or date.today()
    return _parse_td3(lines, today) if fmt == "TD3" else _parse_td1(lines, today)
