"""Face match stage: is the person in the selfie the person on the ID?"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.models.face import FaceBox, FaceMatchResult, FaceMatchStatus
from app.models.verification import Finding, Outcome
from app.services.document_verification.quality import Severity, assess_quality
from app.services.face_match.engine import DetectedFace, FaceDetector, FaceEmbedder
from app.services.ocr.service import ROTATIONS, rotate
from app.services.verdict import decide, sort_findings

# OpenCV's published cosine threshold for SFace (measured on the LFW benchmark):
# at or above it, two faces are considered the same person. Not yet calibrated
# on real ID-vs-selfie pairs, where ID photos are small, printed and years old.
SFACE_COSINE_THRESHOLD = 0.363


@dataclass
class Applicant:
    image: np.ndarray  # turned upright if needed
    face: DetectedFace | None  # the applicant's face, if usable
    largest: DetectedFace | None  # largest face found, usable or not
    rotation: int
    findings: list[Finding]


@dataclass(frozen=True)
class FaceMatchPolicy:
    # Similarity at or above this: match. Higher than OpenCV's threshold to keep
    # false accepts (someone else's ID) rare; the band below goes to review.
    match_threshold: float = 0.45
    # Below this: no match. In between: review by a person.
    review_threshold: float = SFACE_COSINE_THRESHOLD
    # Faces smaller than this (pixels) are too small to compare reliably.
    min_face_size: int = 60
    # In the selfie, another face only counts as a second person if it is at
    # least this fraction of the main face's size. Smaller faces are photos,
    # e.g. on an ID card the applicant is holding up (a common KYC pose).
    other_person_min_ratio: float = 0.3


class FaceMatchService:
    def __init__(self, detector: FaceDetector, embedder: FaceEmbedder,
                 policy: FaceMatchPolicy | None = None) -> None:
        self.detector = detector
        self.embedder = embedder
        self.policy = policy or FaceMatchPolicy()
        if not self.policy.review_threshold <= self.policy.match_threshold:
            raise ValueError("review_threshold must not be above match_threshold")

    def compare(self, id_image: np.ndarray, selfie: np.ndarray) -> FaceMatchResult:
        """Compare the face on an ID document with a selfie. Both images are BGR.

        Raises ``FaceModelUnavailable`` if the model files are missing.
        """
        p = self.policy
        reasons: list[Finding] = []

        def add(code: str, outcome: Outcome, message: str) -> None:
            reasons.append(Finding(code=code, outcome=outcome, message=message))

        # ID: scans and photos often arrive sideways, and a sideways face gives
        # a useless embedding (similarity ~0 for the same person). Use the
        # orientation where the detector is most confident. Many cards also
        # print a small "ghost" copy of the portrait, so use the largest face.
        id_image, id_faces, id_rotation = self._detect_best_rotation(id_image)
        id_face = id_faces[0] if id_faces else None
        if id_face is None:
            add("id_face_not_found", Outcome.retake, "No face found on the ID document photo")
        elif id_face.size < p.min_face_size:
            add("id_face_too_small", Outcome.retake,
                f"Face on the ID is too small ({id_face.size}px); photograph the document closer")

        applicant = self.find_applicant(selfie, label="selfie")
        reasons.extend(applicant.findings)
        selfie, selfie_face = applicant.image, applicant.face

        usable = (id_face is not None and selfie_face is not None
                  and not any(r.outcome == Outcome.retake for r in reasons))
        similarity = None
        status = FaceMatchStatus.not_compared
        if usable:
            a = self.embedder.embed(id_image, id_face)
            b = self.embedder.embed(selfie, selfie_face)
            similarity = round(float(np.dot(a, b)), 4)
            if similarity >= p.match_threshold:
                status = FaceMatchStatus.match
            elif similarity >= p.review_threshold:
                status = FaceMatchStatus.uncertain
                add("face_match_uncertain", Outcome.review,
                    f"Faces are somewhat similar ({similarity:.2f}); a person should compare them")
            else:
                status = FaceMatchStatus.no_match
                add("face_mismatch", Outcome.rejected,
                    f"The selfie does not match the ID photo ({similarity:.2f})")

        reasons = sort_findings(reasons)
        return FaceMatchResult(
            decision=decide(reasons),
            status=status,
            similarity=similarity,
            match_threshold=p.match_threshold,
            review_threshold=p.review_threshold,
            id_face=_box(id_face),
            selfie_face=_box(applicant.largest),
            id_rotation=id_rotation,
            selfie_rotation=applicant.rotation,
            reasons=reasons,
        )

    def find_applicant(self, image: np.ndarray, *, label: str) -> "Applicant":
        """Find the one person in a selfie-style image (selfie or liveness frame).

        Checks image quality, that there is exactly one person (a small face,
        e.g. on an ID card held up, is a photo, not a person) and face size.
        Finding codes are prefixed with ``label`` (e.g. "selfie_face_not_found").
        """
        p = self.policy
        findings: list[Finding] = []

        def add(code: str, outcome: Outcome, message: str) -> None:
            findings.append(Finding(code=f"{label}_{code}", outcome=outcome, message=message))

        name = label.replace("_", " ").capitalize()
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for issue in assess_quality(gray).issues:  # blurry -> unreliable embedding
            # Brightness and glare of the whole frame don't matter for a selfie: a
            # bright window behind the person (seen in a real webcam attempt) is
            # fine. Exposure is checked on the face itself below.
            if issue.code in _WHOLE_FRAME_ONLY:
                continue
            add(issue.code, Outcome.retake if issue.severity == Severity.retake else Outcome.info,
                f"{name}: {issue.message}")

        # Phones store selfies upright, so other orientations are only tried if no face is found.
        image, faces, rotation = self._detect_upright_first(image)
        people = [f for f in faces if f.size >= p.other_person_min_ratio * faces[0].size] if faces else []
        face = people[0] if len(people) == 1 else None
        if not faces:
            add("face_not_found", Outcome.retake, f"{name}: no face found")
        elif len(people) > 1:
            add("multiple_faces", Outcome.retake,
                f"{name}: {len(people)} people in frame; only the applicant should be visible")
        elif face is not None and face.size < p.min_face_size:
            add("face_too_small", Outcome.retake, f"{name}: face is too small; move closer")
            face = None
        if face is not None:
            region = _face_region(image, face)
            if region.size:
                if (region >= 250).mean() > FACE_OVEREXPOSED_ABOVE:
                    add("face_overexposed", Outcome.retake,
                        f"{name}: too much light on your face; move away from direct light")
                elif region.mean() < FACE_TOO_DARK_BELOW:
                    add("face_too_dark", Outcome.retake, f"{name}: your face is too dark; face a light source")
        if any(f.outcome == Outcome.retake for f in findings):
            face = None
        return Applicant(image=image, face=face, largest=faces[0] if faces else None,
                         rotation=rotation, findings=findings)

    def _detect_best_rotation(self, image: np.ndarray) -> tuple[np.ndarray, list[DetectedFace], int]:
        best: tuple[np.ndarray, list[DetectedFace], int] = (image, [], 0)
        for rotation in ROTATIONS:
            rotated = rotate(image, rotation)
            faces = self.detector.detect(rotated)
            if faces and (not best[1] or faces[0].score > best[1][0].score):
                best = (rotated, faces, rotation)
        return best

    def _detect_upright_first(self, image: np.ndarray) -> tuple[np.ndarray, list[DetectedFace], int]:
        for rotation in ROTATIONS:
            rotated = rotate(image, rotation)
            faces = self.detector.detect(rotated)
            if faces:
                return rotated, faces, rotation
        return image, [], 0


_WHOLE_FRAME_ONLY = {"glare", "some_glare", "too_dark"}
FACE_OVEREXPOSED_ABOVE = 0.25  # fraction of near-white pixels on the face
FACE_TOO_DARK_BELOW = 45.0     # mean brightness of the face, 0-255


def _face_region(image: np.ndarray, face: DetectedFace) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    x0, y0 = max(0, face.x), max(0, face.y)
    x1, y1 = min(w, face.x + face.width), min(h, face.y + face.height)
    return gray[y0:y1, x0:x1]


def _box(face: DetectedFace | None) -> FaceBox | None:
    if face is None:
        return None
    return FaceBox(x=face.x, y=face.y, width=face.width, height=face.height, score=round(face.score, 3))
