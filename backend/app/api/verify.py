"""Verification endpoints."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.models.face import FaceMatchResult, KYCResult
from app.models.verification import DocumentVerificationResult
from app.services.document_verification.rules import Policy
from app.services.document_verification.service import DocumentVerificationService
from app.services.face_match.engine import FaceModelUnavailable, SFaceEmbedder, YuNetDetector
from app.services.face_match.service import FaceMatchPolicy, FaceMatchService
from app.services.kyc import KYCService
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


def get_kyc_service(
    documents: DocumentVerificationService = Depends(get_verification_service),
    faces: FaceMatchService = Depends(get_face_match_service),
) -> KYCService:
    return KYCService(documents, faces)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

async def _read_image(file: UploadFile, field: str) -> bytes:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"{field}: upload a JPEG, PNG, WebP, BMP or TIFF image")
    max_bytes = get_settings().max_upload_bytes
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"{field}: image must be under {max_bytes // 1_000_000} MB")
    return data


async def _run(fn: Callable[..., T], *args: object) -> T:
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
) -> DocumentVerificationResult:
    """Check an uploaded passport or ID card image.

    Returns a decision (approved / review / retake / rejected), the reasons
    for it, image quality measurements and the data read from the MRZ.
    """
    data = await _read_image(file, "file")
    return await _run(service.verify, data)


@router.post("/face", response_model=FaceMatchResult)
async def verify_face(
    id_image: UploadFile,
    selfie: UploadFile,
    service: FaceMatchService = Depends(get_face_match_service),
) -> FaceMatchResult:
    """Compare the face on an ID document with a selfie."""
    id_bytes = await _read_image(id_image, "id_image")
    selfie_bytes = await _read_image(selfie, "selfie")

    def compare() -> FaceMatchResult:
        return service.compare(preprocess.decode_image(id_bytes, color=True),
                               preprocess.decode_image(selfie_bytes, color=True))

    return await _run(compare)


@router.post("/kyc", response_model=KYCResult)
async def verify_kyc(
    id_image: UploadFile,
    selfie: UploadFile,
    service: KYCService = Depends(get_kyc_service),
) -> KYCResult:
    """Full check: verify the ID document and match the selfie against it.

    The overall decision is the most severe of the two.
    """
    id_bytes = await _read_image(id_image, "id_image")
    selfie_bytes = await _read_image(selfie, "selfie")
    return await _run(service.verify, id_bytes, selfie_bytes)
