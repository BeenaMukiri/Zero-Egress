"""FastAPI entry point.

Run locally with:  uvicorn app.main:app --host 127.0.0.1 --port 8000
Then open http://127.0.0.1:8000/ for the capture page.
"""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app.api import health, liveness, verify
from app.core import egress_guard
from app.core.config import get_settings

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend" / "public"

# Zero egress in the browser too: the page may only load from, and send to,
# this server. Inline scripts and styles are blocked as well, so injected
# markup can't run code or exfiltrate data.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
        "media-src 'self' blob:; connect-src 'self'; font-src 'self'; object-src 'none'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors {frame_ancestors}"
    ),
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=(), payment=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Opener-Policy": "same-origin",
    # Identity documents and faces must not linger in browser or proxy caches.
    "Cache-Control": "no-store",
}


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

    headers = dict(SECURITY_HEADERS)
    headers["Content-Security-Policy"] = headers["Content-Security-Policy"].format(
        frame_ancestors=settings.frame_ancestors
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        for name, value in headers.items():
            response.headers.setdefault(name, value)
        return response

    app.include_router(health.router)
    app.include_router(verify.router)
    app.include_router(liveness.router)
    # The capture page. Mounted last so API routes take precedence.
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


app = create_app()
