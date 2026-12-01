"""Verification endpoints."""

from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.models.verification import DocumentVerificationResult
from app.services.document_verification.rules import Policy
from app.services.document_verification.service import DocumentVerificationService
from app.services.ocr.engine import OCREngineUnavailable, TesseractEngine
from app.services.ocr.preprocess import InvalidImageError
from app.services.ocr.service import OCRService

router = APIRouter(prefix="/verify", tags=["verify"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}


@lru_cache
def get_ocr_service() -> OCRService:
    settings = get_settings()
    return OCRService(
        # MRZ-trained model first: it reads "<" fillers and names far better.
        # If its model file is missing it's skipped and eng is used alone.
        TesseractEngine(settings.tesseract_cmd, lang="mrz", tessdata_dir=settings.tessdata_dir),
        # General English model as a second opinion; the check digits pick the winner.
        TesseractEngine(settings.tesseract_cmd, lang="eng"),
    )


def get_verification_service(
    ocr: OCRService = Depends(get_ocr_service),
) -> DocumentVerificationService:
    settings = get_settings()
    policy = Policy(min_age=settings.min_age, allow_specimen=settings.allow_specimen_documents)
    return DocumentVerificationService(ocr, policy)


@router.post("/document", response_model=DocumentVerificationResult)
async def verify_document(
    file: UploadFile,
    service: DocumentVerificationService = Depends(get_verification_service),
) -> DocumentVerificationResult:
    """Check an uploaded passport or ID card image.

    Returns a decision (approved / review / retake / rejected), the reasons
    for it, image quality measurements and the data read from the MRZ.
    """
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a JPEG, PNG, WebP, BMP or TIFF image")

    max_bytes = get_settings().max_upload_bytes
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Image must be under {max_bytes // 1_000_000} MB")

    try:
        # OCR is CPU-bound; run it off the event loop so other requests aren't blocked.
        return await run_in_threadpool(service.verify, data)
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except OCREngineUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"OCR engine unavailable: {exc}") from exc
