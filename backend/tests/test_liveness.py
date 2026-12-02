import numpy as np
import pytest

from app.models.verification import Decision
from app.services.face_match.engine import DetectedFace
from app.services.face_match.service import FaceMatchService
from app.services.liveness.challenge import ChallengeError, ChallengeStore, Step
from app.services.liveness.pose import nose_offset_ratio
from app.services.liveness.service import LivenessService
from app.services.ocr.preprocess import decode_image
from tests.helpers import document_png

STRAIGHT, LEFT, RIGHT = 0.01, 0.35, -0.35  # nose offset ratios
TILTED_PHOTO = 0.06  # a printed photo tilted in front of the camera (measured up to 0.084)


def face_with_turn(ratio: float, size: int = 200) -> DetectedFace:
    """A face whose landmarks give exactly this nose offset ratio (eyes 100 px apart)."""
    raw = np.zeros(15, np.float32)
    raw[:4] = (100, 100, size, size)
    raw[4], raw[6] = 150, 250  # right eye x, left eye x (person's right is image left)
    raw[8] = 200 + ratio * 100  # nose x
    raw[14] = 0.95
    return DetectedFace(100, 100, size, size, 0.95, raw)


APPLICANT = np.array([1.0, 0.0])
OTHER = np.array([0.05, float(np.sqrt(1 - 0.05 ** 2))])  # similarity 0.05 with the applicant


class Scene:
    """Fake detector + embedder keyed by image object: each test image contains
    one chosen face and shows one chosen person."""

    def __init__(self):
        self.faces, self.people = {}, {}

    def image(self, ratio, person="applicant"):
        img = decode_image(document_png(600, 800), color=True)
        self.faces[id(img)] = [] if ratio is None else [face_with_turn(ratio)]
        self.people[id(img)] = person
        return img

    def detect(self, image):  # detector
        return self.faces.get(id(image), [])

    def embed(self, image, face):  # embedder
        return APPLICANT if self.people[id(image)] == "applicant" else OTHER


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make(clock=None):
    scene = Scene()
    store = ChallengeStore(ttl_seconds=120, clock=clock or Clock())
    return scene, store, LivenessService(FaceMatchService(scene, scene), store)


def frames_for(scene, challenge, poses=None, people=None):
    poses = poses or {Step.look_straight: STRAIGHT, Step.turn_left: LEFT, Step.turn_right: RIGHT}
    people = people or {}
    return [scene.image(poses[s], people.get(i, "applicant")) for i, s in enumerate(challenge.steps)]


def codes(result):
    return [r.code for r in result.reasons]


# --- Pose measurement ---

def test_nose_offset_ratio():
    assert nose_offset_ratio(face_with_turn(0.0)) == pytest.approx(0.0)
    assert nose_offset_ratio(face_with_turn(0.3)) == pytest.approx(0.3)
    assert nose_offset_ratio(face_with_turn(-0.25)) == pytest.approx(-0.25)


# --- Challenges ---

def test_challenge_is_random_and_well_formed():
    _, store, _ = make()
    orders = set()
    for _ in range(40):
        c = store.create()
        assert c.steps[0] == c.steps[-1] == Step.look_straight
        assert set(c.steps[1:3]) == {Step.turn_left, Step.turn_right}
        orders.add(c.steps)
    assert len(orders) == 2  # both turn orders occur
    assert len({store.create().id for _ in range(50)}) == 50


def test_challenge_single_use():
    _, store, _ = make()
    c = store.create()
    store.consume(c.id)
    with pytest.raises(ChallengeError) as exc:
        store.consume(c.id)
    assert exc.value.code == "already_used"


def test_challenge_expires():
    clock = Clock()
    _, store, _ = make(clock)
    c = store.create()
    clock.now += 121
    with pytest.raises(ChallengeError) as exc:
        store.consume(c.id)
    assert exc.value.code == "expired"


# --- Verification ---

def test_live_person_following_challenge_passes():
    scene, store, service = make()
    c = store.create()
    result = service.verify(c.id, frames_for(scene, c), reference=scene.image(STRAIGHT))
    assert result.decision == Decision.approved, codes(result)
    assert [s.step for s in result.steps] == [s.value for s in c.steps]
    assert all(s.pose_ok for s in result.steps)


def test_tilted_printed_photo_fails_turn_steps():
    scene, store, service = make()
    c = store.create()
    poses = {Step.look_straight: STRAIGHT, Step.turn_left: TILTED_PHOTO, Step.turn_right: -TILTED_PHOTO}
    result = service.verify(c.id, frames_for(scene, c, poses))
    assert result.decision == Decision.retake
    assert codes(result).count("liveness_pose_mismatch") == 2


def test_turns_in_wrong_direction_fail():
    scene, store, service = make()
    c = store.create()
    swapped = {Step.look_straight: STRAIGHT, Step.turn_left: RIGHT, Step.turn_right: LEFT}
    assert service.verify(c.id, frames_for(scene, c, swapped)).decision == Decision.retake


def test_mirrored_frames_accepted_when_declared():
    scene, store, service = make()
    c = store.create()
    mirrored = {Step.look_straight: -STRAIGHT, Step.turn_left: RIGHT, Step.turn_right: LEFT}
    result = service.verify(c.id, frames_for(scene, c, mirrored), mirrored=True)
    assert result.decision == Decision.approved, codes(result)


def test_person_swapped_during_turn_rejected():
    scene, store, service = make()
    c = store.create()
    result = service.verify(c.id, frames_for(scene, c, people={1: "other"}))
    assert result.decision == Decision.rejected
    assert "liveness_different_person" in codes(result)


def test_live_person_who_is_not_the_selfie_person_rejected():
    # Someone else does the liveness check for the person in the selfie.
    scene, store, service = make()
    c = store.create()
    result = service.verify(c.id, frames_for(scene, c), reference=scene.image(STRAIGHT, "other"))
    assert result.decision == Decision.rejected


def test_replayed_challenge_rejected():
    scene, store, service = make()
    c = store.create()
    assert service.verify(c.id, frames_for(scene, c)).decision == Decision.approved
    again = service.verify(c.id, frames_for(scene, c))
    assert again.decision == Decision.rejected
    assert codes(again) == ["liveness_challenge_already_used"]


def test_failed_attempt_also_uses_up_challenge():
    scene, store, service = make()
    c = store.create()
    service.verify(c.id, [])
    assert codes(service.verify(c.id, frames_for(scene, c))) == ["liveness_challenge_already_used"]


def test_expired_challenge_means_retake():
    clock = Clock()
    scene, store, service = make(clock)
    c = store.create()
    clock.now += 500
    assert service.verify(c.id, frames_for(scene, c)).decision == Decision.retake


def test_unknown_challenge_means_retake():
    _, _, service = make()
    result = service.verify("made-up", [])
    assert codes(result) == ["liveness_challenge_unknown"]
    assert result.decision == Decision.retake


def test_wrong_number_of_frames():
    scene, store, service = make()
    c = store.create()
    assert codes(service.verify(c.id, frames_for(scene, c)[:2])) == ["liveness_wrong_frame_count"]


def test_frame_without_face():
    scene, store, service = make()
    c = store.create()
    frames = frames_for(scene, c)
    frames[2] = scene.image(None)
    result = service.verify(c.id, frames)
    assert result.decision == Decision.retake
    assert "liveness_frame_face_not_found" in codes(result)


def test_second_face_in_frame_suggests_putting_id_away():
    scene, store, service = make()
    c = store.create()
    frames = frames_for(scene, c)
    scene.faces[id(frames[1])].append(face_with_turn(0.0, size=150))  # the passport photo, held near the camera
    result = service.verify(c.id, frames)
    message = next(r.message for r in result.reasons if r.code == "liveness_frame_multiple_faces")
    assert "Put your ID document away" in message
