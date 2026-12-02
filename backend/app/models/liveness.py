"""API schemas for the liveness check."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.models.verification import Decision, Finding


class LivenessChallenge(BaseModel):
    challenge_id: str
    steps: list[str] = Field(description="Poses to capture, one photo each, in this order")
    expires_at: datetime
    instructions: list[str] = Field(description="Human-readable text for each step")


class LivenessStepResult(BaseModel):
    step: str
    nose_offset: float | None = Field(
        default=None, description="Head turn measure: ~0 facing the camera, larger when turned"
    )
    pose_ok: bool
    similarity_to_reference: float | None = Field(
        default=None, description="Face similarity to the selfie (or the first frame)"
    )


class LivenessResult(BaseModel):
    check_id: str | None = Field(default=None, description="Reference to this check in the audit log")
    decision: Decision
    reasons: list[Finding]
    steps: list[LivenessStepResult]
