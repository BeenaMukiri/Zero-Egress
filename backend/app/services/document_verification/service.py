"""Document verification stage: image quality + OCR + data rules -> one decision."""

from __future__ import annotations

from datetime import date

import numpy as np

from app.models.document import DocumentOCRResult, OCRStatus
from app.models.verification import DocumentVerificationResult, Finding, Outcome, QualityMetrics
from app.services.document_verification.quality import QualityReport, Severity, assess_quality
from app.services.document_verification.rules import Policy, check_document
from app.services.ocr import preprocess
from app.services.ocr.service import OCRService
from app.services.verdict import decide, sort_findings


class DocumentVerificationService:
    def __init__(self, ocr: OCRService, policy: Policy | None = None) -> None:
        self.ocr = ocr
        self.policy = policy or Policy()

    def verify(self, image_bytes: bytes, *, today: date | None = None) -> DocumentVerificationResult:
        """Raises ``InvalidImageError`` for undecodable images and
        ``OCREngineUnavailable`` if no OCR engine is installed."""
        return self.verify_image(preprocess.decode_image(image_bytes), today=today)

    def verify_image(self, image: np.ndarray, *, today: date | None = None) -> DocumentVerificationResult:
        """Same as ``verify`` for an already decoded grayscale image."""
        today = today or date.today()
        quality = assess_quality(image)
        ocr = self.ocr.extract_from_image(image, today=today)

        reasons = _quality_findings(quality) + _ocr_findings(ocr)
        if ocr.status == OCRStatus.ok and ocr.mrz is not None:
            # Only apply business rules to data whose check digits passed.
            reasons += check_document(ocr.mrz, today=today, policy=self.policy)

        reasons = sort_findings(reasons)
        return DocumentVerificationResult(
            decision=decide(reasons),
            reasons=reasons,
            quality=QualityMetrics(
                width=quality.width,
                height=quality.height,
                blur_score=quality.blur_score,
                glare_fraction=quality.glare_fraction,
                brightness=quality.brightness,
            ),
            ocr=ocr,
        )


def _quality_findings(quality: QualityReport) -> list[Finding]:
    return [
        Finding(code=i.code, outcome=Outcome.retake if i.severity == Severity.retake else Outcome.info,
                message=i.message)
        for i in quality.issues
    ]


def _ocr_findings(ocr: DocumentOCRResult) -> list[Finding]:
    if ocr.status == OCRStatus.mrz_not_found:
        return [Finding(code="mrz_not_found", outcome=Outcome.retake,
                        message="The machine-readable zone could not be read")]
    if ocr.status == OCRStatus.checks_failed:
        failed = [k for k, ok in (ocr.mrz.checks if ocr.mrz else {}).items() if not ok]
        # Usually a misread, so ask for a better photo. Repeated failures on
        # good photos can mean tampering: that escalation belongs to the caller.
        return [Finding(code="mrz_checks_failed", outcome=Outcome.retake,
                        message="MRZ check digits failed" + (f" ({', '.join(failed)})" if failed else ""))]
    return []
