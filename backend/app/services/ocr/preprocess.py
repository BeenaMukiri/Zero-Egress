"""Image decoding and clean-up before OCR. All in memory, nothing written to disk."""

from __future__ import annotations

import cv2
import numpy as np

MAX_PIXELS = 40_000_000  # reject decompression-bomb style images
TARGET_WIDTH = 1200  # MRZ text is small; upscale narrow images so OCR can read it
MRZ_BOTTOM_FRACTION = 0.4  # the MRZ sits in the bottom part of passports and ID cards


class InvalidImageError(ValueError):
    """The uploaded bytes are not a usable image."""


def decode_image(data: bytes, *, color: bool = False) -> np.ndarray:
    """Decode image bytes (JPEG, PNG, ...) into a grayscale array, or BGR if ``color``."""
    if not data:
        raise InvalidImageError("Empty image")
    buf = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise InvalidImageError("Could not decode image")
    h, w = image.shape[:2]
    if h * w > MAX_PIXELS:
        raise InvalidImageError("Image is too large")
    if h < 50 or w < 50:
        raise InvalidImageError("Image is too small")
    return image


def _upscale(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w >= TARGET_WIDTH:
        return image
    scale = TARGET_WIDTH / w
    return cv2.resize(image, (TARGET_WIDTH, int(h * scale)), interpolation=cv2.INTER_CUBIC)


def _binarize(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def mrz_candidates(image: np.ndarray) -> list[np.ndarray]:
    """Images to try for MRZ reading, in order: bottom strip first, then the whole image."""
    image = _upscale(image)
    h = image.shape[0]
    bottom = image[int(h * (1 - MRZ_BOTTOM_FRACTION)) :, :]
    return [_binarize(bottom), _binarize(image)]
