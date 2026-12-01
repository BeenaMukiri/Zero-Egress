from datetime import date

import cv2
import numpy as np
import pytest

from app.models.document import OCRStatus
from app.services.ocr.engine import OCRText
from app.services.ocr.preprocess import InvalidImageError
from app.services.ocr.service import OCRService
from tests.test_mrz import TD3

TODAY = date(2026, 12, 1)


class FakeEngine:
    """Returns pre-set OCR text, one entry per call (last entry repeats)."""

    name = "fake"

    def __init__(self, *texts: str, confidence: float = 0.9) -> None:
        self.texts = list(texts)
        self.confidence = confidence
        self.calls = 0

    def read_text(self, image, *, char_whitelist=None):
        assert image.ndim == 2  # service must pass a grayscale image
        text = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        return OCRText(text=text, confidence=self.confidence)


def png_bytes(width: int = 600, height: int = 400) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((height, width), 255, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_valid_mrz_returns_ok_and_stops_early():
    engine = FakeEngine(TD3)
    result = OCRService(engine).extract_document(png_bytes(), today=TODAY)
    assert result.status == OCRStatus.ok
    assert result.mrz.surname == "ERIKSSON"
    assert result.mrz.valid
    assert result.ocr_engine == "fake"
    assert result.ocr_confidence == 0.9
    assert engine.calls == 1  # bottom strip was enough; whole image not needed


def test_expired_document_flagged():
    result = OCRService(FakeEngine(TD3)).extract_document(png_bytes(), today=TODAY)
    assert result.expired is True  # specimen expired in 2012
    assert "Document has expired" in result.warnings


def test_falls_back_to_full_image():
    engine = FakeEngine("nothing useful here", TD3)
    result = OCRService(engine).extract_document(png_bytes(), today=TODAY)
    assert result.status == OCRStatus.ok
    assert engine.calls == 2


def test_failed_checks_reported():
    tampered = TD3.replace("7408122F", "7508122F")
    result = OCRService(FakeEngine(tampered)).extract_document(png_bytes(), today=TODAY)
    assert result.status == OCRStatus.checks_failed
    assert result.mrz.checks["date_of_birth"] is False
    assert any("date_of_birth" in w for w in result.warnings)


def test_prefers_candidate_with_more_passing_checks():
    worse = TD3.replace("L898902C3", "L898902C4").replace("7408122F", "7508122F")
    better = TD3.replace("7408122F", "7508122F")
    result = OCRService(FakeEngine(worse, better)).extract_document(png_bytes(), today=TODAY)
    assert result.mrz.checks["document_number"] is True


def test_no_mrz():
    result = OCRService(FakeEngine("hello")).extract_document(png_bytes(), today=TODAY)
    assert result.status == OCRStatus.mrz_not_found
    assert result.mrz is None
    assert result.warnings


@pytest.mark.parametrize("data", [b"", b"not an image", png_bytes(20, 20)])
def test_invalid_images_rejected(data):
    with pytest.raises(InvalidImageError):
        OCRService(FakeEngine(TD3)).extract_document(data, today=TODAY)
