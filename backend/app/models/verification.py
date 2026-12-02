"""API schemas for document verification results."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from app.models.document import DocumentOCRResult


class Decision(str, Enum):
    approved = "approved"  # every check passed
    review = "review"  # nothing clearly wrong, but a person should look
    retake = "retake"  # the photo can't be trusted; ask for a new one
    rejected = "rejected"  # the document data fails a rule (expired, under age, ...)


class Outcome(str, Enum):
    """What a single finding pushes the decision towards (most severe wins)."""

    info = "info"
    review = "review"
    retake = "retake"
    rejected = "rejected"


class Finding(BaseModel):
    code: str = Field(description="Stable machine-readable reason, e.g. 'expired'")
    outcome: Outcome
    message: str


class QualityMetrics(BaseModel):
    width: int
    height: int
    blur_score: float = Field(description="Variance of the Laplacian at 1000 px wide; higher is sharper")
    glare_fraction: float = Field(description="Fraction of near-white pixels")
    brightness: float = Field(description="Mean brightness, 0-255")


class DocumentVerificationResult(BaseModel):
    check_id: str | None = Field(default=None, description="Reference to this check in the audit log")
    decision: Decision
    reasons: list[Finding] = Field(description="Every finding, most severe first")
    quality: QualityMetrics
    ocr: DocumentOCRResult
