from fastapi import APIRouter

from app.core import egress_guard
from app.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "egress_guard": egress_guard.is_installed(),
        # Public demo: the page shows a "don't use a real ID" warning.
        "demo": get_settings().demo_mode,
    }
