"""Shared test builders: valid MRZs with chosen data, and realistic test images."""

from __future__ import annotations

from datetime import date

import cv2
import numpy as np

from app.services.ocr.mrz import compute_check_digit


def make_td3(
    *,
    surname: str = "ERIKSSON",
    given_names: str = "ANNA MARIA",
    document_number: str = "L898902C3",
    issuer: str = "UTO",
    nationality: str = "UTO",
    date_of_birth: date = date(1974, 8, 12),
    sex: str = "F",
    expiry: date = date(2030, 4, 15),
    document_type: str = "P",
    optional: str = "",
) -> str:
    """Build a TD3 (passport) MRZ with correct check digits."""
    def pad(s: str, n: int) -> str:
        return s.replace(" ", "<").ljust(n, "<")[:n]

    names = pad(f"{surname}<<{given_names}", 39)
    line1 = pad(document_type, 2) + pad(issuer, 3) + names

    doc = pad(document_number, 9)
    dob = date_of_birth.strftime("%y%m%d")
    exp = expiry.strftime("%y%m%d")
    opt = pad(optional, 14)
    opt_check = str(compute_check_digit(opt)) if optional else "<"
    parts = [doc + str(compute_check_digit(doc)), dob + str(compute_check_digit(dob)),
             exp + str(compute_check_digit(exp)), opt + opt_check]
    composite = str(compute_check_digit("".join(parts)))
    line2 = parts[0] + pad(nationality, 3) + parts[1] + sex + parts[2] + parts[3] + composite
    assert len(line1) == len(line2) == 44
    return line1 + "\n" + line2


def document_png(width: int = 900, height: int = 560, *, blur: float = 0, glare: float = 0,
                 brightness: int = 200) -> bytes:
    """A document-like image: text on a grey card, with optional blur and glare."""
    img = np.full((height, width), brightness, dtype=np.uint8)
    rng = np.random.default_rng(0)
    for y in range(40, height - 20, 36):
        text = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"), 30))
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, int(brightness * 0.15), 2)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if glare:
        axes = (int(width * glare), int(height * glare))
        cv2.ellipse(img, (width // 2, height // 2), axes, 0, 0, 360, 255, -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()
