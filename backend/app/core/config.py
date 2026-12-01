"""Application settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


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


def get_settings() -> Settings:
    return Settings(enforce_egress_guard=_env_bool("ZERO_EGRESS_ENFORCE", True))
