"""Full KYC check: verify the ID document, match the selfie against it, and
check that the selfie comes from a live person."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import cv2

from app.models.document import OCRStatus
from app.models.face import FaceMatchResult, FaceMatchStatus, KYCResult
from app.models.verification import DocumentVerificationResult, Finding, Outcome
from app.services.document_verification.service import DocumentVerificationService
from app.services.face_match.service import FaceMatchService
from app.services.liveness.service import LivenessService
from app.services.ocr import preprocess
from app.services.verdict import decide, sort_findings


@dataclass
class LivenessInput:
    challenge_id: str
    frames: list[bytes]
    mirrored: bool = False


class KYCService:
    def __init__(self, documents: DocumentVerificationService, faces: FaceMatchService,
                 liveness: LivenessService, *, require_liveness: bool = True) -> None:
        self.documents = documents
        self.faces = faces
        self.liveness = liveness
        self.require_liveness = require_liveness

    def verify(self, id_image_bytes: bytes, selfie_bytes: bytes, *,
               liveness: LivenessInput | None = None, today: date | None = None) -> KYCResult:
        """Raises ``InvalidImageError``, ``OCREngineUnavailable`` or ``FaceModelUnavailable``."""
        id_color = preprocess.decode_image(id_image_bytes, color=True)
        selfie = preprocess.decode_image(selfie_bytes, color=True)

        document = self.documents.verify_image(cv2.cvtColor(id_color, cv2.COLOR_BGR2GRAY), today=today)
        face = self.faces.compare(id_color, selfie)
        face = _distrust_mismatch_on_unreadable_id(face, document)
        reasons = document.reasons + face.reasons

        liveness_result = None
        if liveness is not None:
            frames = [preprocess.decode_image(f, color=True) for f in liveness.frames]
            # The selfie is the reference: liveness proves the matched person is live.
            liveness_result = self.liveness.verify(liveness.challenge_id, frames, reference=selfie,
                                                   mirrored=liveness.mirrored)
            reasons += liveness_result.reasons
        elif self.require_liveness:
            reasons.append(Finding(code="liveness_not_performed", outcome=Outcome.review,
                                   message="No liveness check: the selfie could be a photo of a photo"))

        reasons = sort_findings(reasons)
        return KYCResult(decision=decide(reasons), reasons=reasons, document=document,
                         face=face, liveness=liveness_result)


def _distrust_mismatch_on_unreadable_id(face: FaceMatchResult, document: DocumentVerificationResult) -> FaceMatchResult:
    """A face mismatch only counts if the ID photo was good enough to read.

    In a real webcam attempt the passport was too small and blurry for its MRZ
    to be read, and its tiny face photo then "didn't match" the applicant:
    rejected for a bad photo. If the same image was too poor for the text, it's
    too poor to judge the face: ask for a better ID photo instead.
    """
    if face.status != FaceMatchStatus.no_match or document.ocr.status == OCRStatus.ok:
        return face
    reasons = [
        Finding(code="face_unclear_id_photo", outcome=Outcome.retake,
                message="The ID photo wasn't clear enough to compare faces; retake the ID photo closer and in focus")
        if r.code == "face_mismatch" else r
        for r in face.reasons
    ]
    return face.model_copy(update={"reasons": reasons, "decision": decide(reasons)})
