"""Full KYC check: verify the ID document and match the selfie against it."""

from __future__ import annotations

from datetime import date

import cv2

from app.models.face import KYCResult
from app.services.document_verification.service import DocumentVerificationService
from app.services.face_match.service import FaceMatchService
from app.services.ocr import preprocess
from app.services.verdict import most_severe, sort_findings


class KYCService:
    def __init__(self, documents: DocumentVerificationService, faces: FaceMatchService) -> None:
        self.documents = documents
        self.faces = faces

    def verify(self, id_image_bytes: bytes, selfie_bytes: bytes, *, today: date | None = None) -> KYCResult:
        """Raises ``InvalidImageError``, ``OCREngineUnavailable`` or ``FaceModelUnavailable``."""
        id_color = preprocess.decode_image(id_image_bytes, color=True)
        selfie = preprocess.decode_image(selfie_bytes, color=True)

        document = self.documents.verify_image(cv2.cvtColor(id_color, cv2.COLOR_BGR2GRAY), today=today)
        face = self.faces.compare(id_color, selfie)

        return KYCResult(
            decision=most_severe(document.decision, face.decision),
            reasons=sort_findings(document.reasons + face.reasons),
            document=document,
            face=face,
        )
