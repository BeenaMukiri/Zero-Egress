from app.services.document_verification.quality import Severity, assess_quality
from app.services.ocr.preprocess import decode_image
from tests.helpers import document_png


def issues(png: bytes) -> dict[str, Severity]:
    return {i.code: i.severity for i in assess_quality(decode_image(png)).issues}


def test_sharp_well_lit_image_has_no_issues():
    report = assess_quality(decode_image(document_png()))
    assert report.issues == []
    assert not report.needs_retake


def test_heavy_blur_needs_retake():
    assert issues(document_png(blur=6))["blurry"] == Severity.retake


def test_mild_blur_is_a_warning():
    found = issues(document_png(blur=2.5))
    assert found.get("slightly_blurry") == Severity.warning
    assert "blurry" not in found


def test_strong_glare_needs_retake():
    assert issues(document_png(glare=0.3))["glare"] == Severity.retake


def test_some_glare_is_a_warning():
    assert issues(document_png(glare=0.15))["some_glare"] == Severity.warning


def test_dark_image_needs_retake():
    assert issues(document_png(brightness=40))["too_dark"] == Severity.retake


def test_small_image_needs_retake():
    assert issues(document_png(width=400, height=250))["low_resolution"] == Severity.retake
