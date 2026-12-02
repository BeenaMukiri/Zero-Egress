"""Application settings, read from environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# <repo>/ml/models/tessdata (this file is <repo>/backend/app/core/config.py)
_MODELS_DIR = Path(__file__).resolve().parents[3] / "ml" / "models"
DEFAULT_TESSDATA_DIR = _MODELS_DIR / "tessdata"
DEFAULT_FACE_MODEL_DIR = _MODELS_DIR / "face"
DEFAULT_AUDIT_LOG = Path(__file__).resolve().parents[3] / "logs" / "audit.jsonl"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "Zero-Egress KYC"
    # Keep this on. Turning it off should only ever be a deliberate, local debugging step.
    enforce_egress_guard: bool = True
    # Path to the tesseract binary; None means "find it on PATH".
    tesseract_cmd: str | None = None
    max_upload_bytes: int = 10_000_000
    # Folder with extra Tesseract models (mrz.traineddata). See ml/MODELS.md.
    tessdata_dir: Path = DEFAULT_TESSDATA_DIR
    # Verification policy
    min_age: int = 18
    # Accept ICAO specimen documents (fictional "UTO" state). Demos/tests only.
    allow_specimen_documents: bool = False
    # Face match: folder with the YuNet and SFace models. See ml/MODELS.md.
    face_model_dir: Path = DEFAULT_FACE_MODEL_DIR
    # Cosine similarity: >= match -> match, < review -> no match, between -> review.
    face_match_threshold: float = 0.45
    face_review_threshold: float = 0.363
    # Liveness: a full KYC check without it ends in "review" at best.
    require_liveness: bool = True
    liveness_challenge_ttl: float = 120.0  # seconds
    # Tamper-evident record of every check, without personal data. See app/core/audit.py.
    audit_log_enabled: bool = True
    audit_log_path: Path = DEFAULT_AUDIT_LOG
    # Public demo deployment: the page warns visitors not to use a real ID.
    demo_mode: bool = False
    # CSP frame-ancestors: who may show the page in a frame. "'none'" = nobody.
    # A hosted demo page that embeds the app needs its origin here.
    frame_ancestors: str = "'none'"


def get_settings() -> Settings:
    return Settings(
        enforce_egress_guard=_env_bool("ZERO_EGRESS_ENFORCE", True),
        tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", "10000000")),
        tessdata_dir=Path(os.getenv("TESSDATA_DIR") or DEFAULT_TESSDATA_DIR),
        min_age=int(os.getenv("KYC_MIN_AGE", "18")),
        allow_specimen_documents=_env_bool("KYC_ALLOW_SPECIMEN", False),
        face_model_dir=Path(os.getenv("FACE_MODEL_DIR") or DEFAULT_FACE_MODEL_DIR),
        face_match_threshold=float(os.getenv("FACE_MATCH_THRESHOLD", "0.45")),
        face_review_threshold=float(os.getenv("FACE_REVIEW_THRESHOLD", "0.363")),
        require_liveness=_env_bool("KYC_REQUIRE_LIVENESS", True),
        liveness_challenge_ttl=float(os.getenv("LIVENESS_CHALLENGE_TTL", "120")),
        audit_log_enabled=_env_bool("AUDIT_LOG_ENABLED", True),
        audit_log_path=Path(os.getenv("AUDIT_LOG_PATH") or DEFAULT_AUDIT_LOG),
        demo_mode=_env_bool("KYC_DEMO_MODE", False),
        frame_ancestors=_frame_ancestors(os.getenv("FRAME_ANCESTORS")),
    )


def _frame_ancestors(value: str | None) -> str:
    """Validate FRAME_ANCESTORS: "'none'", "'self'" or https:// origins only.

    It goes straight into a response header, so anything else is refused.
    """
    if not value or not value.strip():
        return "'none'"
    sources = value.split()
    for source in sources:
        if source in ("'none'", "'self'"):
            continue
        if not re.fullmatch(r"https://(\*\.)?[a-z0-9-]+(\.[a-z0-9-]+)+", source, re.I):
            raise ValueError(f"FRAME_ANCESTORS: not an https origin: {source!r}")
    if "'none'" in sources and len(sources) > 1:
        raise ValueError("FRAME_ANCESTORS: 'none' can't be combined with other sources")
    return " ".join(sources)
