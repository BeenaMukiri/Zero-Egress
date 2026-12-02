"""The capture page is served locally, with headers that keep the browser from
loading or sending anything anywhere else."""

import re

from fastapi.testclient import TestClient

from app.main import FRONTEND_DIR, app

client = TestClient(app)


def test_capture_page_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Verify your identity" in response.text
    for asset in ("styles.css", "app.js"):
        assert client.get(f"/{asset}").status_code == 200


def test_api_routes_not_shadowed_by_page():
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/liveness/challenge").status_code == 200


def test_content_security_policy_allows_only_this_server():
    csp = client.get("/").headers["content-security-policy"]
    directives = dict(d.strip().split(" ", 1) for d in csp.split(";"))
    for name in ("default-src", "script-src", "style-src", "connect-src", "font-src"):
        assert directives[name] == "'self'", name
    # Camera photos are previewed as local blob: URLs; nothing remote.
    assert "http" not in csp
    assert directives["frame-ancestors"] == "'none'"


def test_other_security_headers_on_api_too():
    headers = client.get("/health").headers
    assert headers["cache-control"] == "no-store"  # no ID data in caches
    assert headers["referrer-policy"] == "no-referrer"
    assert "camera=(self)" in headers["permissions-policy"]


def test_page_references_no_external_resources():
    # Belt and braces next to the CSP: no URL in the page's own files points
    # anywhere but this server.
    for path in FRONTEND_DIR.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", text, re.I), path.name


def test_page_inserts_server_data_as_text_not_html():
    # Server responses (names, messages) must never be parsed as HTML.
    js = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js
