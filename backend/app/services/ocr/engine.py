"""OCR engine interface and local engine adapters.

Every engine must run fully locally. Anything that uploads images to a
remote API does not belong here.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

MRZ_CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"


class OCREngineUnavailable(RuntimeError):
    """The OCR engine (or its binary/model files) is not installed."""


@dataclass
class OCRText:
    text: str  # lines separated by "\n"
    confidence: float | None  # 0.0-1.0, or None if the engine doesn't report it


class OCREngine(Protocol):
    name: str

    def read_text(self, image: np.ndarray, *, char_whitelist: str | None = None) -> OCRText:
        """Read text from a grayscale image."""
        ...


_WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def _find_tesseract() -> str | None:
    """Find tesseract on PATH, or in its default Windows install folder."""
    found = shutil.which("tesseract")
    if found:
        return found
    for path in _WINDOWS_TESSERACT_PATHS:
        if os.path.isfile(path):
            return path
    return None


class TesseractEngine:
    """Tesseract OCR via pytesseract. Runs the local ``tesseract`` binary as a subprocess.

    Needs: ``pip install pytesseract`` and the Tesseract binary installed
    (on Windows, e.g. ``C:/Program Files/Tesseract-OCR/tesseract.exe``;
    point ``TESSERACT_CMD`` at it if it isn't on PATH).

    ``lang`` picks the trained model; ``tessdata_dir`` is the folder holding
    ``<lang>.traineddata`` when it isn't one of Tesseract's bundled models
    (e.g. the MRZ model in ``ml/models/tessdata``).
    """

    def __init__(
        self,
        tesseract_cmd: str | None = None,
        lang: str = "eng",
        tessdata_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.tesseract_cmd = tesseract_cmd
        self.lang = lang
        self.tessdata_dir = Path(tessdata_dir) if tessdata_dir else None
        self.name = f"tesseract-{lang}"

    def read_text(self, image: np.ndarray, *, char_whitelist: str | None = None) -> OCRText:
        try:
            import pytesseract
        except ImportError as exc:
            raise OCREngineUnavailable("pytesseract is not installed") from exc

        cmd = self.tesseract_cmd or _find_tesseract()
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd

        # psm 6: treat the image as a single uniform block of text.
        config = "--psm 6"
        if self.tessdata_dir:
            model = self.tessdata_dir / f"{self.lang}.traineddata"
            if not model.is_file():
                raise OCREngineUnavailable(f"Model file not found: {model}")
            tessdata = self.tessdata_dir.resolve().as_posix()
            if " " in tessdata:
                # pytesseract can't pass a quoted path through to tesseract on Windows.
                raise OCREngineUnavailable(f"Model folder path must not contain spaces: {tessdata}")
            config += f" --tessdata-dir {tessdata}"
        if char_whitelist:
            config += f" -c tessedit_char_whitelist={char_whitelist}"

        try:
            data = pytesseract.image_to_data(
                image, lang=self.lang, config=config, output_type=pytesseract.Output.DICT
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise OCREngineUnavailable("Tesseract binary not found") from exc

        # Rebuild lines from word boxes so line structure is kept.
        lines: dict[tuple[int, int, int], list[str]] = {}
        confidences: list[float] = []
        for i, word in enumerate(data["text"]):
            word = word.strip()
            if not word:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word)
            conf = float(data["conf"][i])
            if conf >= 0:
                confidences.append(conf / 100)

        text = "\n".join(" ".join(words) for _, words in sorted(lines.items()))
        confidence = sum(confidences) / len(confidences) if confidences else None
        return OCRText(text=text, confidence=confidence)
