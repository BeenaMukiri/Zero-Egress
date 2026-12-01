from fastapi import APIRouter

from app.core import egress_guard

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "egress_guard": egress_guard.is_installed()}
