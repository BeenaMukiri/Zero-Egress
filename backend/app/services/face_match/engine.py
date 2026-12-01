"""Face detection and face embedding, run locally with OpenCV's DNN module.

Models (fetched by scripts/fetch_models.py, see ml/MODELS.md):
  - YuNet (MIT): finds faces and 5 landmarks (eyes, nose, mouth corners)
  - SFace (Apache-2.0): turns an aligned face into a 128-number embedding;
    embeddings of the same person point in similar directions

Images and embeddings stay in memory. Embeddings are biometric data: never
log or store them without an explicit retention decision (docs/architecture.md).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class FaceModelUnavailable(RuntimeError):
    """A face model file is missing or couldn't be loaded."""


@dataclass
class DetectedFace:
    x: int
    y: int
    width: int
    height: int
    score: float
    # Raw detector row (box + 5 landmarks + score); the embedder needs it to align the face.
    raw: np.ndarray

    @property
    def size(self) -> int:
        return min(self.width, self.height)


class FaceDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        """Find faces in a BGR image, largest first."""
        ...


class FaceEmbedder(Protocol):
    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Return an L2-normalised embedding for one face in a BGR image."""
        ...


def _require(path: Path) -> str:
    if not path.is_file():
        raise FaceModelUnavailable(f"Model file not found: {path} (run scripts/fetch_models.py)")
    return str(path)


class YuNetDetector:
    def __init__(self, model_path: Path, *, score_threshold: float = 0.7) -> None:
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold
        self._model = None
        # OpenCV DNN models aren't thread-safe and requests run in a thread pool.
        self._lock = threading.Lock()

    def _load(self, size: tuple[int, int]):
        if self._model is None:
            try:
                self._model = cv2.FaceDetectorYN.create(
                    _require(self.model_path), "", size, self.score_threshold, 0.3, 5000
                )
            except cv2.error as exc:
                raise FaceModelUnavailable(f"Could not load {self.model_path}: {exc}") from exc
        self._model.setInputSize(size)
        return self._model

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        h, w = image.shape[:2]
        with self._lock:
            _, rows = self._load((w, h)).detect(image)
        if rows is None:
            return []
        faces = [
            DetectedFace(x=int(r[0]), y=int(r[1]), width=int(r[2]), height=int(r[3]),
                         score=float(r[14]), raw=r)
            for r in rows
        ]
        return sorted(faces, key=lambda f: f.width * f.height, reverse=True)


class SFaceEmbedder:
    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._model = None
        self._lock = threading.Lock()

    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        with self._lock:
            if self._model is None:
                try:
                    self._model = cv2.FaceRecognizerSF.create(_require(self.model_path), "")
                except cv2.error as exc:
                    raise FaceModelUnavailable(f"Could not load {self.model_path}: {exc}") from exc
            aligned = self._model.alignCrop(image, face.raw)  # rotate/scale using the eye landmarks
            feature = self._model.feature(aligned).flatten().astype(np.float64)
        return feature / (np.linalg.norm(feature) or 1.0)
