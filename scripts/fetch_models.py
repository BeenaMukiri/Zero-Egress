"""Download the model files listed in ml/MODELS.md and verify their SHA-256.

This is a one-off SETUP step and the only part of the project that needs
network access. Run it on a connected machine, then copy ml/models/ to the
offline machine if needed. The app never downloads models itself.

Usage:  python scripts/fetch_models.py [--check]
        --check  only verify files already present; download nothing
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# opencv_zoo stores models in Git LFS, served from media.githubusercontent.com.
_OPENCV_ZOO = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
               "48b10fa505aeb51fbd127fc60a5c660040e823b7/models")

MODELS = [
    {
        "path": "ml/models/tessdata/mrz.traineddata",
        "url": "https://raw.githubusercontent.com/DoubangoTelecom/tesseractMRZ/"
               "1e7adfecda5f3c9ae1fb12cf6b4b8c3958c63e46/tessdata_best/mrz.traineddata",
        "sha256": "e44f5b7a6bdd3f382ef3bfa84ee0057f5897946a84a094c26910e0a124f3a9bd",
    },
    {
        "path": "ml/models/face/face_detection_yunet_2023mar.onnx",
        "url": f"{_OPENCV_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
    {
        "path": "ml/models/face/face_recognition_sface_2021dec.onnx",
        "url": f"{_OPENCV_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(model: dict[str, str]) -> None:
    dest = ROOT / model["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temp file and only move it into place once the hash matches.
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(model["url"], timeout=60) as response:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                tmp.write(chunk)
    actual = sha256(tmp_path)
    if actual != model["sha256"]:
        tmp_path.unlink()
        raise SystemExit(f"Hash mismatch for {model['path']}: got {actual}, expected {model['sha256']}")
    tmp_path.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only verify existing files")
    args = parser.parse_args()

    ok = True
    for model in MODELS:
        dest = ROOT / model["path"]
        if dest.is_file() and sha256(dest) == model["sha256"]:
            print(f"ok        {model['path']}")
            continue
        if args.check:
            print(f"MISSING   {model['path']}" if not dest.is_file() else f"BAD HASH  {model['path']}")
            ok = False
            continue
        print(f"fetching  {model['path']}")
        fetch(model)
        print(f"ok        {model['path']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
