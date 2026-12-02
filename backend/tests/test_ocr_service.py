from datetime import date

import cv2
import numpy as np
import pytest

from app.models.document import OCRStatus
from app.services.ocr.engine import OCREngineUnavailable, OCRText, TesseractEngine
from app.services.ocr.preprocess import InvalidImageError
from app.services.ocr.service import OCRService
from tests.helpers import make_td3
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


# --- Multiple engines ---

class UnavailableEngine:
    name = "missing"

    def read_text(self, image, *, char_whitelist=None):
        raise OCREngineUnavailable("not installed")


L1, L2 = TD3.splitlines()
# What the MRZ model got wrong on a real test image: one digit (0 -> 9) in the
# document number. Names and fillers perfect.
MRZ_MODEL_READ = L1 + "\n" + L2.replace("L898902C3", "L898992C3")
# What the eng model got: data line right, fillers next to names read as K/C.
ENG_MODEL_READ = "P<UTOERIKSSONK<<ANNA<MARIAC<<<<KK<6KEKKKKKKKK\n" + L2


def test_data_from_engine_that_passes_checks_names_from_first_engine():
    mrz_model, eng = FakeEngine(MRZ_MODEL_READ), FakeEngine(ENG_MODEL_READ)
    mrz_model.name, eng.name = "mrz", "eng"
    result = OCRService(mrz_model, eng).extract_document(png_bytes(), today=TODAY)
    assert result.status == OCRStatus.ok
    assert result.mrz.document_number == "L898902C3"  # from eng: passes its check
    assert result.mrz.surname == "ERIKSSON"  # from the mrz model: no stray K
    assert result.mrz.given_names == "ANNA MARIA"
    assert result.ocr_engine == "eng+mrz"  # fields from eng, names from the mrz model


def test_second_engine_not_run_after_clean_valid_reading():
    first, second = FakeEngine(TD3), FakeEngine(TD3)
    OCRService(first, second).extract_document(png_bytes(), today=TODAY)
    assert first.calls == 1 and second.calls == 0


def test_unavailable_engine_skipped():
    result = OCRService(UnavailableEngine(), FakeEngine(TD3)).extract_document(png_bytes(), today=TODAY)
    assert result.status == OCRStatus.ok


def test_all_engines_unavailable_raises():
    with pytest.raises(OCREngineUnavailable):
        OCRService(UnavailableEngine(), UnavailableEngine()).extract_document(png_bytes(), today=TODAY)


def test_tesseract_engine_missing_model_file(tmp_path):
    engine = TesseractEngine(lang="mrz", tessdata_dir=tmp_path)
    with pytest.raises(OCREngineUnavailable, match="Model file not found"):
        engine.read_text(np.zeros((100, 100), dtype=np.uint8))


# --- Fixes from testing on a real passport scan ---

def test_passport_type_misread_corrected_from_other_engine():
    # The MRZ model read "P<IND..." as "C<IND...". C is an ID-card code and
    # can't start a passport-format (TD3) MRZ; the other engine read P.
    good = make_td3(issuer="IND", nationality="IND")
    l1, l2 = good.splitlines()
    mrz_model = FakeEngine("C" + l1[1:] + "\n" + l2.replace("L898902C3", "L898902C4"))
    eng = FakeEngine("PC" + l1[2:] + "\n" + l2)  # eng also reads the "<" after P as C
    mrz_model.name, eng.name = "mrz", "eng"
    result = OCRService(mrz_model, eng).extract_document(png_bytes(), today=TODAY)
    assert result.mrz.document_type == "P"


class RotationEngine:
    """Reads the MRZ only from the very wide bottom strip that an upright
    landscape page produces (width > 2.5 x height); never from a sideways page."""

    name = "rotation-fake"

    def __init__(self, text):
        self.text, self.shapes = text, []

    @staticmethod
    def upright(shape) -> bool:
        return shape[1] > 2.5 * shape[0]

    def read_text(self, image, *, char_whitelist=None):
        self.shapes.append(image.shape)
        return OCRText(text=self.text if self.upright(image.shape) else "", confidence=0.9)


class FixedOrientation:
    def __init__(self, rotation):
        self.rotation = rotation

    def detect_rotation(self, image):
        return self.rotation


def test_sideways_document_is_turned_upright():
    # The real passport scan was 90 degrees sideways: no MRZ found until rotated.
    sideways = png_bytes(width=400, height=600)  # portrait: text runs vertically
    engine = RotationEngine(make_td3(issuer="IND", nationality="IND"))
    result = OCRService(engine).extract_document(sideways, today=TODAY)
    assert result.status == OCRStatus.ok
    assert result.rotation in (90, 270)


def test_upright_tried_first_then_orientation_hint():
    engine = RotationEngine(make_td3(issuer="IND", nationality="IND"))
    result = OCRService(engine, orientation=FixedOrientation(270)).extract_document(
        png_bytes(width=400, height=600), today=TODAY)
    assert result.rotation == 270
    # Upright (2 image candidates) failed, then the hinted 270 read on its first candidate:
    # 90 and 180 were never tried.
    assert len(engine.shapes) == 3


def test_upright_document_skips_orientation_detection():
    class CountingOrientation(FixedOrientation):
        calls = 0

        def detect_rotation(self, image):
            CountingOrientation.calls += 1
            return 90

    OCRService(FakeEngine(make_td3(issuer="IND", nationality="IND")),
               orientation=CountingOrientation(90)).extract_document(png_bytes(), today=TODAY)
    assert CountingOrientation.calls == 0
