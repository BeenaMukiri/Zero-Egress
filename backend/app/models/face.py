"""API schemas for face matching and the combined KYC check."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from app.models.liveness import LivenessResult
from app.models.verification import Decision, DocumentVerificationResult, Finding


class FaceMatchStatus(str, Enum):
    match = "match"  # similarity at or above the match threshold
    uncertain = "uncertain"  # between the two thresholds: a person should look
    no_match = "no_match"  # below the review threshold
    not_compared = "not_compared"  # a face couldn't be found/used in one of the images


class FaceBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    score: float = Field(description="Detector confidence, 0-1")


class FaceMatchResult(BaseModel):
    check_id: str | None = Field(default=None, description="Reference to this check in the audit log")
    decision: Decision
    status: FaceMatchStatus
    similarity: float | None = Field(
        default=None, description="Cosine similarity of the two face embeddings, -1 to 1"
    )
    match_threshold: float
    review_threshold: float
    id_face: FaceBox | None = None
    selfie_face: FaceBox | None = None
    id_rotation: int = Field(default=0, description="Degrees clockwise the ID image was turned to find the face")
    selfie_rotation: int = Field(default=0, description="Degrees clockwise the selfie was turned to find the face")
    reasons: list[Finding] = Field(default_factory=list)


class KYCResult(BaseModel):
    check_id: str | None = Field(default=None, description="Reference to this check in the audit log")
    decision: Decision = Field(description="Most severe of the document and face decisions")
    reasons: list[Finding] = Field(description="All findings from both checks, most severe first")
    document: DocumentVerificationResult
    face: FaceMatchResult
    liveness: LivenessResult | None = Field(default=None, description="Present when liveness frames were sent")
