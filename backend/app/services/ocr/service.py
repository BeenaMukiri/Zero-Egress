"""OCR stage: image bytes in, structured and checked document fields out."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

import cv2
import numpy as np

from app.models.document import DocumentOCRResult, MRZFields, OCRStatus
from app.services.ocr import preprocess
from app.services.ocr.engine import MRZ_CHARSET, OCREngine, OCREngineUnavailable
from app.services.ocr.mrz import (
    MRZData,
    MRZParseError,
    combine_readings,
    doc_type_valid,
    parse_mrz,
    rank,
    with_names_from,
)


@dataclass
class _Reading:
    mrz: MRZData
    engine: str
    engine_index: int
    confidence: float | None


ROTATIONS = (0, 90, 180, 270)  # degrees clockwise


def rotate(image: np.ndarray, degrees_clockwise: int) -> np.ndarray:
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return image if degrees_clockwise % 360 == 0 else cv2.rotate(image, codes[degrees_clockwise % 360])


class OrientationDetector(Protocol):
    def detect_rotation(self, image: np.ndarray) -> int | None:
        """Degrees clockwise (0/90/180/270) to turn the image upright, or None if unsure."""
        ...


class OCRService:
    """Runs one or more OCR engines over a document image and merges their MRZ readings.

    Engines are tried in order. Put the one that reads names best first: names
    have no check digit, so they are taken from the earliest engine that read
    the same MRZ format, while check digits pick each data field from any engine.

    Photos and scans often arrive sideways or upside down. The image is tried
    in each orientation (the detector's guess first) until the MRZ reads.
    """

    def __init__(self, *engines: OCREngine, orientation: OrientationDetector | None = None) -> None:
        if not engines:
            raise ValueError("OCRService needs at least one engine")
        self.engines = engines
        self.orientation = orientation

    def extract_document(self, image_bytes: bytes, *, today: date | None = None) -> DocumentOCRResult:
        """Read the MRZ from a document image.

        Raises ``preprocess.InvalidImageError`` for unreadable images and
        ``OCREngineUnavailable`` if none of the engines is installed.
        """
        return self.extract_from_image(preprocess.decode_image(image_bytes), today=today)

    def extract_from_image(self, image: np.ndarray, *, today: date | None = None) -> DocumentOCRResult:
        """Same as ``extract_document`` for an already decoded grayscale image."""
        today = today or date.today()
        # Most captures are upright, so try that first without spending time on
        # orientation detection (which was also wrong by 180 degrees on a real scan).
        best = self._extract_upright(image, today, 0, thorough=True)
        if best.status == OCRStatus.ok:
            return best
        for rotation in self._remaining_rotations(image):
            result = self._extract_upright(rotate(image, rotation), today, rotation, thorough=False)
            if result.status == OCRStatus.ok:
                return result
            if _status_rank(result) > _status_rank(best):
                best = result
        return best

    def _remaining_rotations(self, image: np.ndarray) -> list[int]:
        """90, 180, 270, with the orientation detector's guess first."""
        hint = None
        if self.orientation is not None:
            try:
                hint = self.orientation.detect_rotation(image)
            except OCREngineUnavailable:
                hint = None
        rest = [r for r in ROTATIONS if r != 0]
        return sorted(rest, key=lambda r: r != hint)

    def _extract_upright(self, image: np.ndarray, today: date, rotation: int, *,
                         thorough: bool) -> DocumentOCRResult:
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
            if not readings and not thorough and len(unavailable) < index + 1:
                break  # wrong orientation is the likely cause; don't spend more engines on it

        if len(unavailable) == len(self.engines):
            raise OCREngineUnavailable("; ".join(unavailable))

        if not readings:
            return DocumentOCRResult(
                status=OCRStatus.mrz_not_found,
                ocr_engine="+".join(e.name for e in self.engines),
                rotation=rotation,
                warnings=["No machine-readable zone found. Retake the photo with the "
                          "whole document in frame, in focus and without glare."],
            )

        reading = max(readings, key=lambda r: rank(r.mrz))
        same_format = [r for r in sorted(readings, key=lambda r: r.engine_index)
                       if r.mrz.format == reading.mrz.format]
        merged = combine_readings([r.mrz for r in same_format], today=today)
        contributors = sorted({r.engine for r in same_format if merged is not reading.mrz}
                              or {reading.engine})
        engine_label = "+".join(contributors)
        mrz = with_names_from(merged, self._names_source(reading, readings).mrz)
        mrz = _with_valid_document_type(mrz, [r.mrz for r in same_format])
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
            ocr_engine=engine_label,
            ocr_confidence=reading.confidence,
            rotation=rotation,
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


def _status_rank(result: DocumentOCRResult) -> tuple[int, int]:
    order = {OCRStatus.mrz_not_found: 0, OCRStatus.checks_failed: 1, OCRStatus.ok: 2}
    passed = sum(result.mrz.checks.values()) if result.mrz else 0
    return order[result.status], passed


def _with_valid_document_type(mrz: MRZData, readings: list[MRZData]) -> MRZData:
    """A passport-format MRZ starts with P or V, an ID card one with I, A or C.

    The document code has no check digit, so a misread (P read as C) is
    replaced by another engine's reading when one is valid for the format.
    """
    if not readings:
        return mrz
    first = next((r.document_type[0] for r in readings if doc_type_valid(mrz.format, r.document_type)),
                 mrz.document_type[:1])
    # The second character is usually a "<" filler, which the eng model
    # misreads as C ("P<" read as "PC"); take it from the preferred engine.
    second = readings[0].document_type[1:]
    return replace(mrz, document_type=first + second)
