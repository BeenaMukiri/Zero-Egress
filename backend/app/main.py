"""FastAPI entry point.

Run locally with:  uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from fastapi import FastAPI

from app.api import health, liveness, verify
from app.core import egress_guard
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    if settings.enforce_egress_guard:
        egress_guard.install()

    app = FastAPI(
        title=settings.app_name,
        # The default /docs page loads Swagger UI from a CDN, which would be egress
        # from the browser. Turned off until the assets are served locally.
        docs_url=None,
        redoc_url=None,
    )
    app.include_router(health.router)
    app.include_router(verify.router)
    app.include_router(liveness.router)
    return app


app = create_app()
