"""OCR stage: image bytes in, structured and checked document fields out."""

from __future__ import annotations

from datetime import date

from app.models.document import DocumentOCRResult, MRZFields, OCRStatus
from app.services.ocr import preprocess
from app.services.ocr.engine import MRZ_CHARSET, OCREngine
from app.services.ocr.mrz import MRZData, MRZParseError, parse_mrz, rank


class OCRService:
    def __init__(self, engine: OCREngine) -> None:
        self.engine = engine

    def extract_document(self, image_bytes: bytes, *, today: date | None = None) -> DocumentOCRResult:
        """Read the MRZ from a document image.

        Raises ``preprocess.InvalidImageError`` for unreadable images and
        ``OCREngineUnavailable`` if the engine isn't installed.
        """
        today = today or date.today()
        image = preprocess.decode_image(image_bytes)

        best: tuple[MRZData, float | None] | None = None
        for candidate in preprocess.mrz_candidates(image):
            ocr = self.engine.read_text(candidate, char_whitelist=MRZ_CHARSET)
            try:
                mrz = parse_mrz(ocr.text, today=today)
            except MRZParseError:
                continue
            if mrz.valid:
                best = (mrz, ocr.confidence)
                break
            if best is None or rank(mrz) > rank(best[0]):
                best = (mrz, ocr.confidence)

        if best is None:
            return DocumentOCRResult(
                status=OCRStatus.mrz_not_found,
                ocr_engine=self.engine.name,
                warnings=["No machine-readable zone found. Retake the photo with the "
                          "whole document in frame, in focus and without glare."],
            )

        mrz, confidence = best
        warnings: list[str] = []
        failed = [name for name, ok in mrz.checks.items() if not ok]
        if failed:
            warnings.append(f"Check digit failed for: {', '.join(failed)}")
        if mrz.repairs:
            warnings.append(f"MRZ was hard to read; {mrz.repairs} character(s) corrected "
                            "using the check digits")
        if mrz.date_of_birth is None:
            warnings.append("Date of birth is not a valid date")
        if mrz.expiry_date is None:
            warnings.append("Expiry date is not a valid date")

        expired = mrz.expiry_date < today if mrz.expiry_date else None
        if expired:
            warnings.append("Document has expired")

        return DocumentOCRResult(
            status=OCRStatus.ok if mrz.valid else OCRStatus.checks_failed,
            mrz=_to_fields(mrz),
            expired=expired,
            ocr_engine=self.engine.name,
            ocr_confidence=confidence,
            warnings=warnings,
        )


def _to_fields(mrz: MRZData) -> MRZFields:
    return MRZFields(
        format=mrz.format,
        document_type=mrz.document_type,
        issuing_country=mrz.issuing_country,
        surname=mrz.surname,
        given_names=mrz.given_names,
        document_number=mrz.document_number,
        nationality=mrz.nationality,
        date_of_birth=mrz.date_of_birth,
        sex=mrz.sex,
        expiry_date=mrz.expiry_date,
        optional_data=mrz.optional_data,
        checks=mrz.checks,
        valid=mrz.valid,
        repairs=mrz.repairs,
    )
