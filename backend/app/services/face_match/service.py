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

        # Selfie quality: a blurry or dark selfie gives unreliable embeddings.
        gray_selfie = selfie if selfie.ndim == 2 else cv2.cvtColor(selfie, cv2.COLOR_BGR2GRAY)
        for issue in assess_quality(gray_selfie).issues:
            add(f"selfie_{issue.code}",
                Outcome.retake if issue.severity == Severity.retake else Outcome.info,
                f"Selfie: {issue.message}")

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

        # Selfie: exactly one person. Phones store selfies upright, so other
        # orientations are only tried if no face is found.
        selfie, selfie_faces, selfie_rotation = self._detect_upright_first(selfie)
        people = [f for f in selfie_faces
                  if f.size >= p.other_person_min_ratio * selfie_faces[0].size] if selfie_faces else []
        selfie_face = people[0] if len(people) == 1 else None
        if not selfie_faces:
            add("selfie_face_not_found", Outcome.retake, "No face found in the selfie")
        elif len(people) > 1:
            add("selfie_multiple_faces", Outcome.retake,
                f"{len(people)} people in the selfie; only the applicant should be in frame")
        elif selfie_face is not None and selfie_face.size < p.min_face_size:
            add("selfie_face_too_small", Outcome.retake, "Face in the selfie is too small; move closer")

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
            selfie_face=_box(selfie_faces[0] if selfie_faces else None),
            id_rotation=id_rotation,
            selfie_rotation=selfie_rotation,
            reasons=reasons,
        )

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


def _box(face: DetectedFace | None) -> FaceBox | None:
    if face is None:
        return None
    return FaceBox(x=face.x, y=face.y, width=face.width, height=face.height, score=round(face.score, 3))
