"""What goes into the audit log: an explicit allow-list, nothing else.

Never logged: images, names, document numbers, dates of birth or expiry,
nationality or issuing country, face embeddings, and reason *messages*
(they can contain personal values, e.g. "Document expired on 2012-04-15").
Reason *codes* are logged instead.

Adding a field here is a privacy decision. Fields are copied one by one on
purpose, so a new field in a result model never reaches the log by accident.
"""

from __future__ import annotations

from typing import Any

from app.models.face import FaceMatchResult, KYCResult
from app.models.liveness import LivenessResult
from app.models.verification import DocumentVerificationResult, Finding


def _reasons(reasons: list[Finding]) -> list[dict[str, str]]:
    return [{"code": r.code, "outcome": r.outcome.value} for r in reasons]


def document(result: DocumentVerificationResult) -> dict[str, Any]:
    ocr, mrz, q = result.ocr, result.ocr.mrz, result.quality
    return {
        "decision": result.decision.value,
        "reasons": _reasons(result.reasons),
        "quality": {"width": q.width, "height": q.height, "blur_score": q.blur_score,
                    "glare_fraction": q.glare_fraction, "brightness": q.brightness},
        "ocr": {
            "status": ocr.status.value,
            "engine": ocr.ocr_engine,
            "rotation": ocr.rotation,
            "format": mrz.format if mrz else None,
            "document_type": mrz.document_type[:1] if mrz else None,  # P, I, ... : a category, not an identifier
            "checks": dict(mrz.checks) if mrz else None,
            "repairs": mrz.repairs if mrz else None,
            "expired": ocr.expired,
        },
    }


def face(result: FaceMatchResult) -> dict[str, Any]:
    return {
        "decision": result.decision.value,
        "reasons": _reasons(result.reasons),
        "status": result.status.value,
        "similarity": result.similarity,
        "match_threshold": result.match_threshold,
        "review_threshold": result.review_threshold,
        "id_face_found": result.id_face is not None,
        "selfie_face_found": result.selfie_face is not None,
        "id_rotation": result.id_rotation,
        "selfie_rotation": result.selfie_rotation,
    }


def liveness(result: LivenessResult) -> dict[str, Any]:
    return {
        "decision": result.decision.value,
        "reasons": _reasons(result.reasons),
        "steps": [{"step": s.step, "pose_ok": s.pose_ok, "nose_offset": s.nose_offset,
                   "similarity": s.similarity_to_reference} for s in result.steps],
    }


def kyc(result: KYCResult) -> dict[str, Any]:
    return {
        "decision": result.decision.value,
        "reasons": _reasons(result.reasons),
        "document": document(result.document),
        "face": face(result.face),
        "liveness": liveness(result.liveness) if result.liveness else None,
    }
