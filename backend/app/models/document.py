"""API schemas for document OCR results."""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class OCRStatus(str, Enum):
    ok = "ok"  # MRZ found and every check digit passed
    checks_failed = "checks_failed"  # MRZ found but a check failed: misread or tampered
    mrz_not_found = "mrz_not_found"  # no MRZ could be read from the image


class MRZFields(BaseModel):
    format: str = Field(description="TD3 (passport) or TD1 (ID card)")
    document_type: str
    issuing_country: str
    surname: str
    given_names: str
    document_number: str
    nationality: str
    date_of_birth: date | None
    sex: str
    expiry_date: date | None
    optional_data: str
    checks: dict[str, bool] = Field(description="Result of each ICAO check digit")
    valid: bool
    repairs: int = Field(
        default=0,
        description="Characters corrected to make the check digits pass. Non-zero means "
        "the image was hard to read; consider manual review.",
    )


class DocumentOCRResult(BaseModel):
    status: OCRStatus
    mrz: MRZFields | None = None
    expired: bool | None = None
    ocr_engine: str
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    rotation: int = Field(default=0, description="Degrees clockwise the image was turned to read it")
    warnings: list[str] = Field(default_factory=list)
