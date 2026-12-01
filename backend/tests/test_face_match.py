import math
from pathlib import Path

import numpy as np
import pytest

from app.models.face import FaceMatchStatus
from app.models.verification import Decision, Finding, Outcome
from app.services.face_match.engine import (
    DetectedFace,
    FaceModelUnavailable,
    SFaceEmbedder,
    YuNetDetector,
)
from app.services.face_match.service import FaceMatchPolicy, FaceMatchService
from app.services.ocr.preprocess import decode_image
from app.services.verdict import decide, most_severe
from tests.helpers import document_png

FACE_MODELS = Path(__file__).resolve().parents[2] / "ml" / "models" / "face"


def face(size: int = 150, x: int = 100, y: int = 100) -> DetectedFace:
    return DetectedFace(x=x, y=y, width=size, height=size, score=0.95, raw=np.zeros(15, np.float32))


class FakeDetector:
    """First call is the ID image, second the selfie."""

    def __init__(self, id_faces, selfie_faces):
        self.results = [id_faces, selfie_faces]
        self.calls = 0

    def detect(self, image):
        result = self.results[min(self.calls, 1)]
        self.calls += 1
        return result


class FakeEmbedder:
    """Returns unit vectors whose dot product is exactly ``similarity``."""

    def __init__(self, similarity: float):
        self.vectors = [np.array([1.0, 0.0]),
                        np.array([similarity, math.sqrt(max(0.0, 1 - similarity ** 2))])]
        self.faces_seen: list[DetectedFace] = []

    def embed(self, image, f):
        self.faces_seen.append(f)
        return self.vectors[len(self.faces_seen) - 1]


def good_image():
    return decode_image(document_png(), color=True)


def compare(id_faces, selfie_faces, similarity=0.8, selfie=None, policy=None):
    embedder = FakeEmbedder(similarity)
    service = FaceMatchService(FakeDetector(id_faces, selfie_faces), embedder, policy)
    return service.compare(good_image(), selfie if selfie is not None else good_image()), embedder


def codes(result):
    return [r.code for r in result.reasons]


def test_same_person_approved():
    result, _ = compare([face()], [face()], similarity=0.8)
    assert result.decision == Decision.approved
    assert result.status == FaceMatchStatus.match
    assert result.similarity == pytest.approx(0.8)
    assert result.reasons == []


def test_borderline_similarity_goes_to_review():
    result, _ = compare([face()], [face()], similarity=0.40)
    assert result.decision == Decision.review
    assert result.status == FaceMatchStatus.uncertain
    assert codes(result) == ["face_match_uncertain"]


def test_different_person_rejected():
    result, _ = compare([face()], [face()], similarity=0.1)
    assert result.decision == Decision.rejected
    assert result.status == FaceMatchStatus.no_match
    assert codes(result) == ["face_mismatch"]


@pytest.mark.parametrize("similarity, status", [
    (0.45, FaceMatchStatus.match),       # exactly the match threshold
    (0.363, FaceMatchStatus.uncertain),  # exactly the review threshold
    (0.3629, FaceMatchStatus.no_match),
])
def test_threshold_boundaries(similarity, status):
    result, _ = compare([face()], [face()], similarity=similarity)
    assert result.status == status


def test_thresholds_configurable():
    result, _ = compare([face()], [face()], similarity=0.5,
                        policy=FaceMatchPolicy(match_threshold=0.6, review_threshold=0.4))
    assert result.status == FaceMatchStatus.uncertain


def test_invalid_thresholds_refused():
    with pytest.raises(ValueError):
        FaceMatchService(FakeDetector([], []), FakeEmbedder(0),
                         FaceMatchPolicy(match_threshold=0.3, review_threshold=0.5))


def test_no_face_on_id_means_retake_and_nothing_compared():
    result, embedder = compare([], [face()])
    assert result.decision == Decision.retake
    assert result.status == FaceMatchStatus.not_compared
    assert "id_face_not_found" in codes(result)
    assert embedder.faces_seen == []


def test_no_face_in_selfie_means_retake():
    result, _ = compare([face()], [])
    assert result.decision == Decision.retake
    assert "selfie_face_not_found" in codes(result)


def test_two_people_in_selfie_means_retake():
    result, embedder = compare([face()], [face(), face(x=300)])
    assert result.decision == Decision.retake
    assert "selfie_multiple_faces" in codes(result)
    assert embedder.faces_seen == []


def test_tiny_faces_mean_retake():
    result, _ = compare([face(size=30)], [face()])
    assert "id_face_too_small" in codes(result)
    result, _ = compare([face()], [face(size=30)])
    assert "selfie_face_too_small" in codes(result)


def test_id_ghost_image_uses_largest_face():
    # Many ID cards print a second, smaller copy of the portrait.
    main, ghost = face(size=200), face(size=70, x=600)
    result, embedder = compare([main, ghost], [face()])
    assert result.decision == Decision.approved
    assert embedder.faces_seen[0] is main


def test_blurry_selfie_means_retake_and_nothing_compared():
    blurry = decode_image(document_png(blur=6), color=True)
    result, embedder = compare([face()], [face()], selfie=blurry)
    assert result.decision == Decision.retake
    assert "selfie_blurry" in codes(result)
    assert embedder.faces_seen == []


# --- Shared verdict logic ---

def test_most_severe_decision():
    assert most_severe(Decision.approved, Decision.review) == Decision.review
    assert most_severe(Decision.retake, Decision.rejected) == Decision.rejected
    assert most_severe(Decision.approved, Decision.approved) == Decision.approved


def test_decide_ignores_info():
    assert decide([Finding(code="x", outcome=Outcome.info, message="")]) == Decision.approved


# --- Real model files (skipped if not fetched) ---

needs_models = pytest.mark.skipif(not (FACE_MODELS / "face_detection_yunet_2023mar.onnx").is_file(),
                                  reason="face models not fetched")


@needs_models
def test_real_detector_finds_no_face_in_document_without_photo():
    detector = YuNetDetector(FACE_MODELS / "face_detection_yunet_2023mar.onnx")
    assert detector.detect(good_image()) == []


@needs_models
def test_real_embedder_returns_unit_vector():
    embedder = SFaceEmbedder(FACE_MODELS / "face_recognition_sface_2021dec.onnx")
    raw = np.array([200, 150, 200, 240, 260, 240, 340, 240, 300, 290, 270, 330, 330, 330, 0.9], np.float32)
    v = embedder.embed(good_image(), DetectedFace(200, 150, 200, 240, 0.9, raw))
    assert v.shape == (128,)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_missing_model_file_reported(tmp_path):
    with pytest.raises(FaceModelUnavailable, match="fetch_models"):
        YuNetDetector(tmp_path / "missing.onnx").detect(good_image())
