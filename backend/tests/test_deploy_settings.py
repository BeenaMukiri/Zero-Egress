"""Settings used by a hosted demo: demo mode and who may frame the page."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import _frame_ancestors
from app.main import create_app


def _csp_directives(client: TestClient) -> dict[str, str]:
    csp = client.get("/").headers["content-security-policy"]
    return dict(d.strip().split(" ", 1) for d in csp.split(";"))


def test_frame_ancestors_default_is_none(monkeypatch):
    monkeypatch.delenv("FRAME_ANCESTORS", raising=False)
    assert _csp_directives(TestClient(create_app()))["frame-ancestors"] == "'none'"


def test_frame_ancestors_from_env(monkeypatch):
    monkeypatch.setenv("FRAME_ANCESTORS", "https://huggingface.co")
    directives = _csp_directives(TestClient(create_app()))
    assert directives["frame-ancestors"] == "https://huggingface.co"
    assert directives["connect-src"] == "'self'"  # still sends nowhere else


@pytest.mark.parametrize("value", [None, "", "  "])
def test_frame_ancestors_blank_means_none(value):
    assert _frame_ancestors(value) == "'none'"


@pytest.mark.parametrize("value", ["'self'", "https://huggingface.co https://*.hf.space"])
def test_frame_ancestors_valid(value):
    assert _frame_ancestors(value) == value


@pytest.mark.parametrize(
    "value",
    ["http://huggingface.co", "*", "https:", "https://a.com; script-src *",
     "'none' https://a.com", "'unsafe-inline'", "javascript:alert(1)"],
)
def test_frame_ancestors_rejects_unsafe_values(value):
    with pytest.raises(ValueError):
        _frame_ancestors(value)


def test_demo_mode_reported_by_health(monkeypatch):
    monkeypatch.setenv("KYC_DEMO_MODE", "1")
    assert TestClient(create_app()).get("/health").json()["demo"] is True
