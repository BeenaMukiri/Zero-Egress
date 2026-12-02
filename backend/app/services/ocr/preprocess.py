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


# Band detection runs on a copy this wide; if nothing is found, on a larger
# copy (a small passport far from the camera has tiny text).
_DETECT_WIDTHS = (1000, 1800)
_BAND_MIN_ASPECT = 5.0    # the two MRZ lines merge into one long band
_BAND_MIN_WIDTH = 0.12    # of the image width
_BAND_OUT_WIDTH = 1400    # straightened band is scaled to this width before OCR


Rect = tuple[tuple[float, float], tuple[float, float], float]


def _normalise(rect: Rect) -> Rect:
    """Long side as width, angle of the long side in (-90, 90] degrees.

    OpenCV's minAreaRect angle convention differs between versions and can
    report a nearly level line as -84 degrees with width and height swapped,
    so the angle is taken from the box's longest edge instead.
    """
    (cx, cy), (rw, rh), _ = rect
    pts = cv2.boxPoints(rect)
    edges = [pts[1] - pts[0], pts[2] - pts[1]]
    long_edge = max(edges, key=lambda e: float(np.hypot(*e)))
    angle = float(np.degrees(np.arctan2(long_edge[1], long_edge[0])))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return (cx, cy), (max(rw, rh), min(rw, rh)), angle


def _merge_stacked_lines(rects: list[Rect]) -> list[Rect]:
    """Join parallel bands lying directly above one another.

    When the text is large (a scan, or a passport close to the camera) the two
    MRZ lines don't blur into one blob and are found separately, but the MRZ
    can only be parsed with both lines together.
    """
    rects = sorted(rects, key=lambda r: r[0][1])
    merged: list[Rect] = []
    for r in rects:
        if merged:
            (px, py), (pw, ph), pa = merged[-1]
            (cx, cy), (cw, ch), ca = r
            overlap = min(px + pw / 2, cx + cw / 2) - max(px - pw / 2, cx - cw / 2)
            # MRZ lines are equally long (unlike other printed lines) and about
            # 3x their blob height apart (the blob is thinner than the text).
            if (abs(pa - ca) < 4 and abs(cy - py) < 4 * max(ph, ch)
                    and min(pw, cw) / max(pw, cw) > 0.7 and overlap > 0.6 * min(pw, cw)):
                points = np.vstack([cv2.boxPoints(merged[-1]), cv2.boxPoints(r)])
                merged[-1] = _normalise(cv2.minAreaRect(points))
                continue
        merged.append(r)
    return merged


def find_mrz_bands(image: np.ndarray, max_bands: int = 2) -> list[np.ndarray]:
    """Find MRZ-like text bands anywhere in the image, straightened and cropped.

    A passport held up to a webcam fills only part of the frame and is rarely
    level: on a simulated webcam frame a 4 degree tilt stopped the MRZ being
    found at all. The MRZ has a distinctive shape, two long rows of dense
    dark characters, so: emphasise dark text (black-hat), keep horizontal
    character edges (Sobel), merge characters and the two lines into one blob,
    and keep long, thin blobs. Each is rotated level and enlarged.
    """
    for detect_width in _DETECT_WIDTHS:
        if detect_width > image.shape[1] * 1.5:
            break  # don't invent detail by enlarging far beyond the photo itself
        bands = _find_bands_at(image, detect_width, max_bands)
        if bands:
            return bands
    return []


def _find_bands_at(image: np.ndarray, detect_width: int, max_bands: int) -> list[np.ndarray]:
    h, w = image.shape[:2]
    scale = detect_width / w
    small = cv2.resize(image, (detect_width, max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    small = cv2.GaussianBlur(small, (3, 3), 0)

    blackhat = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    grad = np.absolute(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1))
    grad = (255 * (grad - grad.min()) / max(float(grad.max() - grad.min()), 1e-6)).astype(np.uint8)
    grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    _, mask = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 15)))
    mask = cv2.erode(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        (cx, cy), (rw, rh), angle = _normalise(cv2.minAreaRect(c))
        if rh < 5 or rw < _BAND_MIN_WIDTH * detect_width or rw / rh < _BAND_MIN_ASPECT or abs(angle) > 30:
            continue
        rects.append(((cx, cy), (rw, rh), angle))
    rects = _merge_stacked_lines(rects)
    rects.sort(key=lambda r: r[1][0] * r[1][1], reverse=True)

    bands = []
    for (cx, cy), (rw, rh), angle in rects[:max_bands]:
        # Back to full resolution, rotate the whole image level around the band, crop with margin.
        cx, cy, rw, rh = cx / scale, cy / scale, rw / scale, rh / scale
        rotation = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        level = cv2.warpAffine(image, rotation, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pad_x, pad_y = rw * 0.04, rh * 0.35
        x0, x1 = int(max(0, cx - rw / 2 - pad_x)), int(min(w, cx + rw / 2 + pad_x))
        y0, y1 = int(max(0, cy - rh / 2 - pad_y)), int(min(h, cy + rh / 2 + pad_y))
        crop = level[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        factor = _BAND_OUT_WIDTH / crop.shape[1]
        crop = cv2.resize(crop, (_BAND_OUT_WIDTH, max(1, int(crop.shape[0] * factor))),
                          interpolation=cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA)
        bands.append(crop)
    return bands


def mrz_candidates(image: np.ndarray) -> list[np.ndarray]:
    """Images to try for MRZ reading, in order: the bottom strip (where the MRZ
    is on a scan or close-up), then any MRZ-like bands found anywhere (webcam
    and phone photos), then the whole image."""
    upscaled = _upscale(image)
    h = upscaled.shape[0]
    bottom = upscaled[int(h * (1 - MRZ_BOTTOM_FRACTION)) :, :]
    bands = [_binarize(b) for b in find_mrz_bands(image)]
    return [_binarize(bottom), *bands, _binarize(upscaled)]
