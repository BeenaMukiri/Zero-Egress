"""Verification endpoints."""

from __future__ import annotations

from collections.abc import Callable
import uuid
from functools import lru_cache
from typing import TypeVar

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from pydantic import BaseModel

from app.core.audit import AuditLog
from app.core.config import get_settings
from app.models.face import FaceMatchResult, KYCResult
from app.models.verification import DocumentVerificationResult
from app.services import audit_summary
from app.services.document_verification.rules import Policy
from app.services.document_verification.service import DocumentVerificationService
from app.services.face_match.engine import FaceModelUnavailable, SFaceEmbedder, YuNetDetector
from app.services.face_match.service import FaceMatchPolicy, FaceMatchService
from app.services.kyc import KYCService, LivenessInput
from app.services.liveness.challenge import ChallengeStore
from app.services.liveness.service import LivenessService
from app.services.ocr import preprocess
from app.services.ocr.engine import OCREngineUnavailable, TesseractEngine, TesseractOrientation
from app.services.ocr.preprocess import InvalidImageError
from app.services.ocr.service import OCRService

router = APIRouter(prefix="/verify", tags=["verify"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}
T = TypeVar("T")


# --------------------------------------------------------------------------- #
# Services (built once, overridable in tests)
# --------------------------------------------------------------------------- #

@lru_cache
def get_ocr_service() -> OCRService:
    settings = get_settings()
    return OCRService(
        # MRZ-trained model first: it reads "<" fillers and names far better.
        # If its model file is missing it's skipped and eng is used alone.
        TesseractEngine(settings.tesseract_cmd, lang="mrz", tessdata_dir=settings.tessdata_dir),
        # General English model as a second opinion; check digits pick each field.
        TesseractEngine(settings.tesseract_cmd, lang="eng"),
        # Scans and photos often arrive sideways: guess which way to try first.
        orientation=TesseractOrientation(settings.tesseract_cmd),
    )


@lru_cache
def get_face_match_service() -> FaceMatchService:
    settings = get_settings()
    return FaceMatchService(
        YuNetDetector(settings.face_model_dir / "face_detection_yunet_2023mar.onnx"),
        SFaceEmbedder(settings.face_model_dir / "face_recognition_sface_2021dec.onnx"),
        FaceMatchPolicy(match_threshold=settings.face_match_threshold,
                        review_threshold=settings.face_review_threshold),
    )


def get_verification_service(
    ocr: OCRService = Depends(get_ocr_service),
) -> DocumentVerificationService:
    settings = get_settings()
    policy = Policy(min_age=settings.min_age, allow_specimen=settings.allow_specimen_documents)
    return DocumentVerificationService(ocr, policy)


@lru_cache
def get_challenge_store() -> ChallengeStore:
    # One store per process: challenges live in memory (see challenge.py).
    return ChallengeStore(ttl_seconds=get_settings().liveness_challenge_ttl)


def get_liveness_service(
    faces: FaceMatchService = Depends(get_face_match_service),
    challenges: ChallengeStore = Depends(get_challenge_store),
) -> LivenessService:
    return LivenessService(faces, challenges)


def get_kyc_service(
    documents: DocumentVerificationService = Depends(get_verification_service),
    faces: FaceMatchService = Depends(get_face_match_service),
    liveness: LivenessService = Depends(get_liveness_service),
) -> KYCService:
    return KYCService(documents, faces, liveness, require_liveness=get_settings().require_liveness)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

async def read_image(file: UploadFile, field: str) -> bytes:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"{field}: upload a JPEG, PNG, WebP, BMP or TIFF image")
    max_bytes = get_settings().max_upload_bytes
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"{field}: image must be under {max_bytes // 1_000_000} MB")
    return data


@lru_cache
def get_audit_log() -> AuditLog | None:
    settings = get_settings()
    return AuditLog(settings.audit_log_path) if settings.audit_log_enabled else None


R = TypeVar("R", bound=BaseModel)


async def audited(event: str, audit: AuditLog | None, fn: Callable[[], R],
                  summarize: Callable[[R], dict]) -> R:
    """Run a check, record it in the audit log (without personal data) and
    return the result with its ``check_id``. Failed checks are recorded too."""
    check_id = uuid.uuid4().hex
    try:
        result = await run_checked(fn)
    except HTTPException as exc:
        if audit is not None:
            await run_in_threadpool(audit.record, event, check_id,
                                    {"outcome": "error", "http_status": exc.status_code,
                                     "error": type(exc.__cause__).__name__ if exc.__cause__ else "HTTPException"})
        raise
    if audit is not None:
        await run_in_threadpool(audit.record, event, check_id, summarize(result))
    return result.model_copy(update={"check_id": check_id})


async def run_checked(fn: Callable[..., T], *args: object) -> T:
    """Run CPU-bound work off the event loop and map failures to HTTP errors."""
    try:
        return await run_in_threadpool(fn, *args)
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except OCREngineUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"OCR engine unavailable: {exc}") from exc
    except FaceModelUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Face model unavailable: {exc}") from exc


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@router.post("/document", response_model=DocumentVerificationResult)
async def verify_document(
    file: UploadFile,
    service: DocumentVerificationService = Depends(get_verification_service),
    audit: AuditLog | None = Depends(get_audit_log),
) -> DocumentVerificationResult:
    """Check an uploaded passport or ID card image.

    Returns a decision (approved / review / retake / rejected), the reasons
    for it, image quality measurements and the data read from the MRZ.
    """
    data = await read_image(file, "file")
    return await audited("document", audit, lambda: service.verify(data), audit_summary.document)


@router.post("/face", response_model=FaceMatchResult)
async def verify_face(
    id_image: UploadFile,
    selfie: UploadFile,
    service: FaceMatchService = Depends(get_face_match_service),
    audit: AuditLog | None = Depends(get_audit_log),
) -> FaceMatchResult:
    """Compare the face on an ID document with a selfie."""
    id_bytes = await read_image(id_image, "id_image")
    selfie_bytes = await read_image(selfie, "selfie")

    def compare() -> FaceMatchResult:
        return service.compare(preprocess.decode_image(id_bytes, color=True),
                               preprocess.decode_image(selfie_bytes, color=True))

    return await audited("face", audit, compare, audit_summary.face)


@router.post("/kyc", response_model=KYCResult)
async def verify_kyc(
    id_image: UploadFile,
    selfie: UploadFile,
    challenge_id: str | None = Form(default=None),
    liveness_frames: list[UploadFile] | None = File(default=None),
    mirrored: bool = Form(default=False),
    service: KYCService = Depends(get_kyc_service),
    audit: AuditLog | None = Depends(get_audit_log),
) -> KYCResult:
    """Full check: verify the ID document, match the selfie against it and,
    with ``challenge_id`` + ``liveness_frames`` (from POST /liveness/challenge),
    check that the selfie comes from a live person.

    The overall decision is the most severe finding across all checks.
    """
    id_bytes = await read_image(id_image, "id_image")
    selfie_bytes = await read_image(selfie, "selfie")
    liveness = None
    if challenge_id is not None or liveness_frames:
        if not challenge_id or not liveness_frames:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                                "Send both challenge_id and liveness_frames, or neither")
        frames = [await read_image(f, f"liveness_frames[{i}]") for i, f in enumerate(liveness_frames)]
        liveness = LivenessInput(challenge_id, frames, mirrored)

    def run() -> KYCResult:
        return service.verify(id_bytes, selfie_bytes, liveness=liveness)

    return await audited("kyc", audit, run, audit_summary.kyc)
