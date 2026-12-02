from datetime import date

import pytest

from app.models.document import MRZFields
from app.models.verification import Outcome
from app.services.document_verification.countries import ISO_3166_ALPHA3, is_valid_code
from app.services.document_verification.rules import Policy, age_on, check_document

TODAY = date(2026, 12, 2)
POLICY = Policy(allow_specimen=True)


def fields(**overrides) -> MRZFields:
    data = dict(
        format="TD3", document_type="P", issuing_country="UTO", surname="ERIKSSON",
        given_names="ANNA MARIA", document_number="L898902C3", nationality="UTO",
        date_of_birth=date(1974, 8, 12), sex="F", expiry_date=date(2030, 4, 15),
        optional_data="", checks={"composite": True}, valid=True, repairs=0,
    )
    data.update(overrides)
    return MRZFields(**data)


def codes(mrz: MRZFields, policy: Policy = POLICY) -> dict[str, Outcome]:
    return {f.code: f.outcome for f in check_document(mrz, today=TODAY, policy=policy)}


def test_valid_adult_passport_has_no_findings():
    assert codes(fields()) == {}


def test_expired():
    assert codes(fields(expiry_date=date(2026, 12, 1)))["expired"] == Outcome.rejected


def test_expires_today_is_not_expired():
    found = codes(fields(expiry_date=TODAY))
    assert "expired" not in found
    assert found["expires_soon"] == Outcome.info


@pytest.mark.parametrize("dob, under_age", [
    (date(2008, 12, 3), True),   # 18th birthday is tomorrow
    (date(2008, 12, 2), False),  # 18 today
])
def test_minimum_age_boundary(dob, under_age):
    assert ("under_minimum_age" in codes(fields(date_of_birth=dob))) is under_age


def test_minimum_age_is_configurable():
    mrz = fields(date_of_birth=date(2010, 1, 1))  # 16
    assert "under_minimum_age" in codes(mrz)
    assert "under_minimum_age" not in codes(mrz, Policy(min_age=16, allow_specimen=True))


def test_age_on_leap_day_birthday():
    assert age_on(date(2008, 2, 29), date(2026, 2, 28)) == 17
    assert age_on(date(2008, 2, 29), date(2026, 3, 1)) == 18


def test_birth_date_in_future():
    assert codes(fields(date_of_birth=date(2027, 1, 1)))["birth_date_in_future"] == Outcome.rejected


def test_implausible_age_goes_to_review():
    assert codes(fields(date_of_birth=date(1900, 1, 1)))["implausible_age"] == Outcome.review


def test_expiry_too_far_in_future_goes_to_review():
    assert codes(fields(expiry_date=date(2040, 1, 1)))["expiry_too_far"] == Outcome.review


def test_expiry_before_birth():
    found = codes(fields(date_of_birth=date(2000, 1, 1), expiry_date=date(1999, 1, 1)))
    assert found["expiry_before_birth"] == Outcome.rejected


def test_visa_not_accepted():
    assert codes(fields(document_type="V"))["document_type_not_accepted"] == Outcome.rejected


@pytest.mark.parametrize("doc_type", ["P", "PM", "I", "ID", "A", "C"])
def test_passports_and_id_cards_accepted(doc_type):
    assert "document_type_not_accepted" not in codes(fields(document_type=doc_type))


def test_unknown_nationality_goes_to_review_not_reject():
    assert codes(fields(nationality="QQQ"))["nationality_unknown"] == Outcome.review


def test_specimen_country_only_when_allowed():
    assert "issuing_country_unknown" in codes(fields(), Policy())
    assert "issuing_country_unknown" not in codes(fields(), POLICY)


def test_repaired_mrz_goes_to_review():
    assert codes(fields(repairs=1))["mrz_repaired"] == Outcome.review


def test_country_codes():
    assert len(ISO_3166_ALPHA3) == 249
    for code in ["IND", "USA", "GBR", "DEU", "D", "D<<", "XXA", "RKS"]:
        assert is_valid_code(code), code
    assert not is_valid_code("UTO")
    assert is_valid_code("UTO", allow_specimen=True)
    assert not is_valid_code("ABC")


def test_impossible_document_type_is_review_not_reject():
    # Real scan at 50% resolution: every engine read the passport's "P" as "O".
    found = codes(fields(document_type="O"))
    assert found == {"document_type_unreadable": Outcome.review}


def test_id_card_code_on_passport_format_is_review():
    assert codes(fields(format="TD3", document_type="I"))["document_type_unreadable"] == Outcome.review


def test_real_visa_still_rejected():
    assert codes(fields(document_type="V"))["document_type_not_accepted"] == Outcome.rejected
