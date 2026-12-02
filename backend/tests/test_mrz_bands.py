"""Finding the MRZ anywhere in a photo: webcam frames hold the document small,
off-centre and slightly tilted (a real webcam attempt never found the MRZ)."""

import cv2
import numpy as np
import pytest

from app.services.ocr.preprocess import find_mrz_bands, mrz_candidates
from tests.helpers import make_td3

MRZ = make_td3(issuer="IND", nationality="IND").splitlines()


def card(width=900):
    h = int(width * 0.68)
    img = np.full((h, width), 225, np.uint8)
    scale = width / 900 * 0.78
    cv2.putText(img, "REPUBLIC OF UTOPIA  PASSPORT", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, scale, 60, 2)
    for i, y in enumerate(range(110, h - 200, 40)):
        cv2.putText(img, f"FIELD {i}  SAMPLE TEXT", (300, y), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, 70, 2)
    cv2.rectangle(img, (30, 90), (260, h - 190), 120, -1)  # photo
    # Like a real MRZ: both lines span ~92% of the page, 1.5 text-heights apart.
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, width // 450)
    (tw, th), _ = cv2.getTextSize(MRZ[1], font, 1.0, thickness)
    fs = 0.92 * width / tw
    line_h = th * fs
    for i, line in enumerate(MRZ):
        y = int(h - 0.08 * h - (1 - i) * 1.5 * line_h)  # real pages have a margin below the MRZ
        cv2.putText(img, line, (int(0.04 * width), y), font, fs, 10, thickness)
    return img


def in_frame(doc, angle, frame=(1080, 1920)):
    pad = 60  # rotate on a larger canvas so the card's corners aren't clipped
    doc = cv2.copyMakeBorder(doc, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mask0 = cv2.copyMakeBorder(np.full((doc.shape[0] - 2 * pad, doc.shape[1] - 2 * pad), 255, np.uint8),
                               pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    h, w = doc.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    rotated = cv2.warpAffine(doc, m, (w, h), borderValue=0)
    mask = cv2.warpAffine(mask0, m, (w, h))
    out = np.random.default_rng(1).integers(60, 160, frame, dtype=np.uint8)  # busy background
    y, x = (frame[0] - h) // 2 + 80, (frame[1] - w) // 2 - 150
    roi = out[y:y + h, x:x + w]
    roi[mask > 0] = rotated[mask > 0]
    return out


def row_profile_peaks(band):
    """Number of text rows in a straightened band (dark-pixel runs across rows)."""
    dark = (band < 100).mean(axis=1) > 0.05
    return int(np.sum(dark[1:] & ~dark[:-1]) + dark[0])


@pytest.mark.parametrize("angle", [0, 4, -6])
def test_tilted_document_in_webcam_frame(angle):
    bands = find_mrz_bands(in_frame(card(), angle))
    assert bands, "MRZ band not found"
    band = bands[0]
    assert band.shape[1] == 1400 and band.shape[1] / band.shape[0] > 4
    assert row_profile_peaks(band) == 2  # both MRZ lines, levelled


def test_stacked_mrz_lines_merged_into_one_band():
    # A scan or close-up: the two lines are found separately (measured on a real
    # passport scan: 794 and 793 px wide, 43 px apart, ~15 px tall) and must be joined.
    from app.services.ocr.preprocess import _merge_stacked_lines
    line1 = ((524.5, 1153.7), (794.0, 14.8), -2.3)
    line2 = ((526.2, 1196.5), (792.7, 16.4), -2.3)
    printed_field = ((540.1, 961.4), (312.1, 13.2), -2.3)  # a shorter printed line above
    merged = _merge_stacked_lines([printed_field, line1, line2])
    assert len(merged) == 2
    band = max(merged, key=lambda r: r[1][0] * r[1][1])
    assert band[1][1] > 50  # now tall enough to hold both lines
    assert abs(band[2] - -2.3) < 1


def test_lines_far_apart_or_unequal_not_merged():
    from app.services.ocr.preprocess import _merge_stacked_lines
    a = ((500, 500), (800, 15), 0.0)
    far = ((500, 700), (800, 15), 0.0)       # too far below
    short = ((500, 540), (300, 15), 0.0)     # close, but much shorter: not an MRZ line
    assert len(_merge_stacked_lines([a, far])) == 2
    assert len(_merge_stacked_lines([a, short])) == 2


def test_bands_offered_as_ocr_candidates():
    candidates = mrz_candidates(in_frame(card(), 5))
    assert len(candidates) >= 3  # bottom strip, band(s), whole image
