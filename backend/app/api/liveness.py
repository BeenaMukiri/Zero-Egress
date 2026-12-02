"""Liveness endpoints: get a challenge, then send one photo per step."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.verify import audited, get_audit_log, get_challenge_store, get_liveness_service, read_image
from app.core.audit import AuditLog
from app.services import audit_summary
from app.models.liveness import LivenessChallenge, LivenessResult
from app.services.liveness.challenge import ChallengeStore
from app.services.liveness.service import INSTRUCTIONS, LivenessService
from app.services.ocr import preprocess

router = APIRouter(prefix="/liveness", tags=["liveness"])


@router.post("/challenge", response_model=LivenessChallenge)
def create_challenge(store: ChallengeStore = Depends(get_challenge_store)) -> LivenessChallenge:
    """Start a liveness check. Capture one photo per step, in order, before it expires.

    Each challenge can be verified once, pass or fail.
    """
    challenge = store.create()
    return LivenessChallenge(
        challenge_id=challenge.id,
        steps=[s.value for s in challenge.steps],
        expires_at=datetime.fromtimestamp(challenge.expires_at, tz=timezone.utc),
        instructions=[INSTRUCTIONS[s] for s in challenge.steps],
    )


@router.post("/verify", response_model=LivenessResult)
async def verify_liveness(
    challenge_id: str = Form(...),
    frames: list[UploadFile] = File(..., description="One photo per challenge step, in order"),
    selfie: UploadFile | None = File(default=None, description="Optional: prove this selfie's person is live"),
    mirrored: bool = Form(default=False, description="Frames are mirror images (front-camera preview)"),
    service: LivenessService = Depends(get_liveness_service),
    audit: AuditLog | None = Depends(get_audit_log),
) -> LivenessResult:
    """Check the photos against the challenge. Usually called via POST /verify/kyc instead."""
    frame_bytes = [await read_image(f, f"frames[{i}]") for i, f in enumerate(frames)]
    selfie_bytes = await read_image(selfie, "selfie") if selfie is not None else None

    def run() -> LivenessResult:
        images = [preprocess.decode_image(b, color=True) for b in frame_bytes]
        reference = preprocess.decode_image(selfie_bytes, color=True) if selfie_bytes else None
        return service.verify(challenge_id, images, reference=reference, mirrored=mirrored)

    return await audited("liveness", audit, run, audit_summary.liveness)
