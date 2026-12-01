"""OCR stage: image bytes in, structured and checked document fields out."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from app.models.document import DocumentOCRResult, MRZFields, OCRStatus
from app.services.ocr import preprocess
from app.services.ocr.engine import MRZ_CHARSET, OCREngine, OCREngineUnavailable
from app.services.ocr.mrz import MRZData, MRZParseError, parse_mrz, rank, with_names_from


@dataclass
class _Reading:
    mrz: MRZData
    engine: str
    engine_index: int
    confidence: float | None


class OCRService:
    """Runs one or more OCR engines over a document image and keeps the best MRZ reading.

    Engines are tried in order. Put the one that reads names best first: names
    have no check digit, so they are taken from the earliest engine that read
    the same MRZ format, while the check digits pick the best data line from
    any engine.
    """

    def __init__(self, *engines: OCREngine) -> None:
        if not engines:
            raise ValueError("OCRService needs at least one engine")
        self.engines = engines

    def extract_document(self, image_bytes: bytes, *, today: date | None = None) -> DocumentOCRResult:
        """Read the MRZ from a document image.

        Raises ``preprocess.InvalidImageError`` for unreadable images and
        ``OCREngineUnavailable`` if none of the engines is installed.
        """
        return self.extract_from_image(preprocess.decode_image(image_bytes), today=today)

    def extract_from_image(self, image: np.ndarray, *, today: date | None = None) -> DocumentOCRResult:
        """Same as ``extract_document`` for an already decoded grayscale image."""
        today = today or date.today()
        candidates = preprocess.mrz_candidates(image)

        readings: list[_Reading] = []
        unavailable: list[str] = []
        for index, engine in enumerate(self.engines):
            try:
                for candidate in candidates:
                    ocr = engine.read_text(candidate, char_whitelist=MRZ_CHARSET)
                    try:
                        mrz = parse_mrz(ocr.text, today=today)
                    except MRZParseError:
                        continue
                    readings.append(_Reading(mrz, engine.name, index, ocr.confidence))
                    if mrz.valid:
                        break  # this engine is done; no need for the next image candidate
            except OCREngineUnavailable as exc:
                unavailable.append(f"{engine.name}: {exc}")
                continue
            if any(r.mrz.valid and r.mrz.repairs == 0 for r in readings):
                break  # a clean, fully checked reading: no need for more engines

        if len(unavailable) == len(self.engines):
            raise OCREngineUnavailable("; ".join(unavailable))

        reading = max(readings, key=lambda r: rank(r.mrz), default=None)
        if reading is None:
            return DocumentOCRResult(
                status=OCRStatus.mrz_not_found,
                ocr_engine="+".join(e.name for e in self.engines),
                warnings=["No machine-readable zone found. Retake the photo with the "
                          "whole document in frame, in focus and without glare."],
            )

        mrz = with_names_from(reading.mrz, self._names_source(reading, readings).mrz)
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
            ocr_engine=reading.engine,
            ocr_confidence=reading.confidence,
            warnings=warnings,
        )

    @staticmethod
    def _names_source(best: _Reading, readings: list[_Reading]) -> _Reading:
        """Earliest engine's best reading of the same format; names come from it."""
        same_format = [r for r in readings if r.mrz.format == best.mrz.format]
        first_engine = min(r.engine_index for r in same_format)
        return max((r for r in same_format if r.engine_index == first_engine),
                   key=lambda r: rank(r.mrz))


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
