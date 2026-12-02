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


ID_SIZE = (900, 560)      # width, height of test ID images (landscape)
SELFIE_SIZE = (600, 800)  # test selfies (portrait)


class FakeDetector:
    """Tells ID and selfie apart by image size; a rotated ID matches neither, so
    it 'finds' faces only in the orientation the test sets up."""

    def __init__(self, id_faces, selfie_faces, sideways_id_faces=None):
        self.by_shape = {(ID_SIZE[1], ID_SIZE[0]): id_faces,
                         (SELFIE_SIZE[1], SELFIE_SIZE[0]): selfie_faces}
        if sideways_id_faces is not None:
            self.by_shape[(ID_SIZE[0], ID_SIZE[1])] = sideways_id_faces

    def detect(self, image):
        return self.by_shape.get(image.shape[:2], [])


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
    return decode_image(document_png(*ID_SIZE), color=True)


def good_selfie(**kwargs):
    return decode_image(document_png(*SELFIE_SIZE, **kwargs), color=True)


def compare(id_faces, selfie_faces, similarity=0.8, selfie=None, policy=None):
    embedder = FakeEmbedder(similarity)
    service = FaceMatchService(FakeDetector(id_faces, selfie_faces), embedder, policy)
    return service.compare(good_image(), selfie if selfie is not None else good_selfie()), embedder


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


def face_scored(score: float, size: int = 150) -> DetectedFace:
    f = face(size)
    f.score = score
    return f


def test_sideways_id_uses_orientation_with_most_confident_face():
    # Real passport scan: sideways face scored 0.86 and gave similarity 0.003
    # with the same person's selfie; upright it scored 0.96 and matched at 0.58.
    detector = FakeDetector(id_faces=[face_scored(0.86)], selfie_faces=[face()],
                            sideways_id_faces=[face_scored(0.96)])
    embedder = FakeEmbedder(0.8)
    result = FaceMatchService(detector, embedder).compare(good_image(), good_selfie())
    assert result.id_rotation in (90, 270)
    assert embedder.faces_seen[0].score == 0.96


def test_photo_on_held_id_card_is_not_a_second_person():
    # Real selfie: applicant (479px face) holding a PAN card whose photo (30px)
    # was detected as a second face.
    result, _ = compare([face()], [face(size=479), face(size=30, x=550)])
    assert "selfie_multiple_faces" not in codes(result)
    assert result.decision == Decision.approved


def test_second_person_of_similar_size_still_caught():
    result, _ = compare([face()], [face(size=479), face(size=200, x=550)])
    assert "selfie_multiple_faces" in codes(result)


def test_blurry_selfie_means_retake_and_nothing_compared():
    blurry = good_selfie(blur=6)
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


# --- Exposure is judged on the face, not the whole frame (real webcam attempt) ---

import cv2  # noqa: E402


def selfie_with(face_value=None, bright_background=False):
    img = good_selfie()
    if bright_background:
        img[:, img.shape[1] // 2 :] = 255  # a blown-out window beside the person (face is on the left)
    if face_value is not None:
        img[100:250, 100:250] = face_value  # the face box used by face()
    return img


def test_bright_background_in_selfie_is_fine():
    result, _ = compare([face()], [face()], selfie=selfie_with(bright_background=True))
    assert not any("glare" in c for c in codes(result)), codes(result)
    assert result.decision == Decision.approved


def test_overexposed_face_means_retake():
    result, _ = compare([face()], [face()], selfie=selfie_with(face_value=255))
    assert "selfie_face_overexposed" in codes(result)
    assert result.decision == Decision.retake


def test_dark_face_means_retake():
    result, _ = compare([face()], [face()], selfie=selfie_with(face_value=20))
    assert "selfie_face_too_dark" in codes(result)
