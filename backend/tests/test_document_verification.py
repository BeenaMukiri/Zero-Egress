from datetime import date

from app.models.verification import Decision
from app.services.document_verification.rules import Policy
from app.services.document_verification.service import DocumentVerificationService
from app.services.ocr.service import OCRService
from tests.helpers import document_png, make_td3
from tests.test_ocr_service import FakeEngine

TODAY = date(2026, 12, 2)


def verify(ocr_text: str, png: bytes | None = None, policy: Policy | None = None):
    service = DocumentVerificationService(OCRService(FakeEngine(ocr_text)),
                                          policy or Policy(allow_specimen=True))
    return service.verify(png or document_png(), today=TODAY)


def reason_codes(result) -> list[str]:
    return [r.code for r in result.reasons]


def test_valid_document_approved():
    result = verify(make_td3())
    assert result.decision == Decision.approved
    assert result.reasons == []
    assert result.ocr.mrz.surname == "ERIKSSON"
    assert result.quality.blur_score > 100


def test_expired_document_rejected():
    result = verify(make_td3(expiry=date(2020, 1, 1)))
    assert result.decision == Decision.rejected
    assert "expired" in reason_codes(result)


def test_minor_rejected():
    result = verify(make_td3(date_of_birth=date(2012, 5, 5)))
    assert result.decision == Decision.rejected
    assert "under_minimum_age" in reason_codes(result)


def test_no_mrz_means_retake():
    result = verify("nothing readable")
    assert result.decision == Decision.retake
    assert "mrz_not_found" in reason_codes(result)


def test_failed_check_digits_mean_retake_and_rules_not_applied():
    # Expired AND tampered: the tampered data can't be trusted, so it isn't
    # rejected as "expired" but sent back for a better photo.
    l1, l2 = make_td3(expiry=date(2020, 1, 1)).splitlines()
    tampered = l1 + "\n" + l2[:13] + "8" + l2[14:]  # change first digit of birth date
    result = verify(tampered)
    assert result.decision == Decision.retake
    assert "mrz_checks_failed" in reason_codes(result)
    assert "expired" not in reason_codes(result)


def test_quality_issue_is_only_a_note_when_mrz_read():
    # Real webcam attempt: a bright window counted as "glare" while the passport
    # read perfectly. If the data was read and checked, the photo was good enough.
    for png in (document_png(blur=6), document_png(glare=0.3)):
        result = verify(make_td3(), png=png)
        assert result.decision == Decision.approved, reason_codes(result)
        assert all(r.outcome.value == "info" for r in result.reasons)


def test_quality_issue_explains_failed_read():
    result = verify("unreadable", png=document_png(glare=0.3))
    assert result.decision == Decision.retake
    assert {"glare", "mrz_not_found"} <= set(reason_codes(result))
    assert next(r for r in result.reasons if r.code == "glare").outcome.value == "retake"


def test_rejection_outranks_retake():
    # The data was read and checked, and it's expired: a better photo won't help.
    result = verify(make_td3(expiry=date(2020, 1, 1)), png=document_png(glare=0.3))
    assert result.decision == Decision.rejected
    assert reason_codes(result)[0] == "expired"  # most severe first


def test_unknown_nationality_goes_to_review():
    result = verify(make_td3(nationality="QQQ"))
    assert result.decision == Decision.review


def test_quality_warning_alone_still_approved():
    result = verify(make_td3(), png=document_png(blur=2.5))
    assert result.decision == Decision.approved
    assert "slightly_blurry" in reason_codes(result)


def test_specimen_goes_to_review_under_production_policy():
    result = verify(make_td3(), policy=Policy())
    assert result.decision == Decision.review
    assert "issuing_country_unknown" in reason_codes(result)


def test_real_country_passport_approved_in_production_policy():
    result = verify(make_td3(issuer="IND", nationality="IND"), policy=Policy())
    assert result.decision == Decision.approved
