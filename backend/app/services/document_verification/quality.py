"""Image quality checks: is the photo good enough to trust what was read from it?

Thresholds were calibrated on generated document images (see the numbers in
the comments) and should be re-tuned once real photos are available: real
photos have more texture, which raises the blur score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

_NORMALISED_WIDTH = 1000  # blur score depends on scale, so measure at a fixed width

# Variance of the Laplacian at 1000 px wide. On generated images OCR still
# worked at 16 and failed at 6. On a real passport scan: original 382, OCR
# worked at 129 (blur sigma 1) and failed at 27 (sigma 2), where the failed
# check digits already lead to "retake". Re-tune with more real photos.
BLUR_RETAKE_BELOW = 8.0
BLUR_WARN_BELOW = 40.0
# Fraction of near-white (>= 250) pixels: reflections from a laminate or flash.
GLARE_WARN_ABOVE = 0.05
GLARE_RETAKE_ABOVE = 0.15
DARK_RETAKE_BELOW = 60.0  # mean brightness, 0-255
MIN_SHORT_SIDE = 300  # pixels


class Severity(str, Enum):
    warning = "warning"  # usable, but worth a human look if anything else is off
    retake = "retake"  # don't trust results from this photo


@dataclass
class QualityIssue:
    code: str
    severity: Severity
    message: str


@dataclass
class QualityReport:
    width: int
    height: int
    blur_score: float
    glare_fraction: float
    brightness: float
    issues: list[QualityIssue] = field(default_factory=list)

    @property
    def needs_retake(self) -> bool:
        return any(i.severity == Severity.retake for i in self.issues)


def assess_quality(image: np.ndarray) -> QualityReport:
    """Measure blur, glare, brightness and resolution of a grayscale image."""
    h, w = image.shape[:2]
    resized = cv2.resize(image, (_NORMALISED_WIDTH, max(1, int(h * _NORMALISED_WIDTH / w))),
                         interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(resized, cv2.CV_64F).var())
    glare = float((image >= 250).mean())
    brightness = float(image.mean())

    report = QualityReport(width=w, height=h, blur_score=round(blur, 1),
                           glare_fraction=round(glare, 4), brightness=round(brightness, 1))
    add = report.issues.append

    if min(w, h) < MIN_SHORT_SIDE:
        add(QualityIssue("low_resolution", Severity.retake,
                         f"Image is too small ({w}x{h}); move closer or use a higher resolution"))
    if blur < BLUR_RETAKE_BELOW:
        add(QualityIssue("blurry", Severity.retake, "Image is too blurry; hold the camera still and focus"))
    elif blur < BLUR_WARN_BELOW:
        add(QualityIssue("slightly_blurry", Severity.warning, "Image is slightly blurry"))
    if glare > GLARE_RETAKE_ABOVE:
        add(QualityIssue("glare", Severity.retake, "Strong glare on the document; avoid direct light or flash"))
    elif glare > GLARE_WARN_ABOVE:
        add(QualityIssue("some_glare", Severity.warning, "Some glare on the document"))
    if brightness < DARK_RETAKE_BELOW:
        add(QualityIssue("too_dark", Severity.retake, "Image is too dark; use more light"))
    return report
