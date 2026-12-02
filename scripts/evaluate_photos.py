"""Run every verification stage on real photos and print what each one found.

For testing and calibration on a developer machine. Nothing is written to
disk or sent anywhere; results are only printed to this terminal.

Put images in data/raw/ (gitignored), named by role:
    id*.jpg       photo of a passport photo page or ID card with an MRZ
    selfie*.jpg   selfie of the person on the ID
    other*.jpg    selfie of someone else (should NOT match)

Usage (from the repo root):
    python scripts/evaluate_photos.py [folder]       default folder: data/raw
    python scripts/evaluate_photos.py --specimen     also accept ICAO specimen documents
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.api.verify import get_face_match_service, get_ocr_service  # noqa: E402
from app.core import egress_guard  # noqa: E402
from app.services.document_verification.rules import Policy  # noqa: E402
from app.services.document_verification.service import DocumentVerificationService  # noqa: E402
from app.services.ocr.preprocess import InvalidImageError, decode_image  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def images(folder: Path, prefix: str) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in IMAGE_SUFFIXES and p.stem.lower().startswith(prefix))


def show_document(path: Path, service: DocumentVerificationService) -> None:
    start = time.perf_counter()
    result = service.verify(path.read_bytes())
    q, ocr, mrz = result.quality, result.ocr, result.ocr.mrz
    print(f"\n=== {path.name}  ({time.perf_counter() - start:.1f}s)")
    print(f"  decision : {result.decision.value}")
    print(f"  quality  : {q.width}x{q.height}  blur={q.blur_score}  glare={q.glare_fraction}  "
          f"brightness={q.brightness}")
    print(f"  ocr      : {ocr.status.value}  engine={ocr.ocr_engine}")
    if mrz:
        print(f"  format   : {mrz.format}  type={mrz.document_type}  issuer={mrz.issuing_country}  "
              f"nationality={mrz.nationality}")
        print(f"  name     : {mrz.surname} / {mrz.given_names}")
        print(f"  number   : {mrz.document_number}")
        print(f"  dates    : born {mrz.date_of_birth}  expires {mrz.expiry_date}  sex {mrz.sex}")
        print(f"  checks   : {mrz.checks}  repairs={mrz.repairs}")
    for r in result.reasons:
        print(f"  - [{r.outcome.value}] {r.code}: {r.message}")


def show_faces(id_path: Path, selfie_path: Path, expect_match: bool) -> None:
    service = get_face_match_service()
    try:
        result = service.compare(decode_image(id_path.read_bytes(), color=True),
                                 decode_image(selfie_path.read_bytes(), color=True))
    except InvalidImageError as exc:
        print(f"  {id_path.name} vs {selfie_path.name}: invalid image ({exc})")
        return
    sim = "n/a" if result.similarity is None else f"{result.similarity:.3f}"
    expected = "same person" if expect_match else "different person"
    correct = ""
    if result.similarity is not None:
        ok = (result.status.value == "match") if expect_match else (result.status.value == "no_match")
        correct = "  OK" if ok else "  <-- WRONG" if result.status.value != "uncertain" else "  (uncertain)"
    id_size = result.id_face.width if result.id_face else "-"
    selfie_size = result.selfie_face.width if result.selfie_face else "-"
    print(f"  {id_path.name} vs {selfie_path.name}: similarity={sim}  {result.status.value}  "
          f"[{expected}]{correct}   face px: id={id_size} selfie={selfie_size}")
    for r in result.reasons:
        if r.code not in ("face_mismatch", "face_match_uncertain"):
            print(f"      - [{r.outcome.value}] {r.code}: {r.message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--specimen", action="store_true", help="accept ICAO specimen (UTO) documents")
    args = parser.parse_args()

    egress_guard.install()  # same protection as the running app
    folder = Path(args.folder)
    ids, selfies, others = images(folder, "id"), images(folder, "selfie"), images(folder, "other")
    print(f"Folder: {folder}\n  {len(ids)} ID image(s), {len(selfies)} selfie(s), {len(others)} other selfie(s)")
    if not ids:
        print("\nNo images named id*.jpg found. See the top of this script for naming.")
        return 1

    service = DocumentVerificationService(get_ocr_service(), Policy(allow_specimen=args.specimen))
    print("\n##### DOCUMENTS")
    for path in ids:
        show_document(path, service)

    if selfies or others:
        print("\n##### FACES  (match >= 0.45, review 0.363-0.45, no match < 0.363)")
        for id_path in ids:
            for s in selfies:
                show_faces(id_path, s, expect_match=True)
            for o in others:
                show_faces(id_path, o, expect_match=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
