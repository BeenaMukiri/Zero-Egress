import pytest
from fastapi.testclient import TestClient

from app.api.verify import get_ocr_service
from app.main import app
from app.services.ocr.engine import OCREngineUnavailable
from app.services.ocr.service import OCRService
from tests.test_mrz import TD3
from tests.test_ocr_service import FakeEngine, png_bytes


class UnavailableEngine:
    name = "missing"

    def read_text(self, image, *, char_whitelist=None):
        raise OCREngineUnavailable("Tesseract binary not found")


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_engine(engine) -> None:
    app.dependency_overrides[get_ocr_service] = lambda: OCRService(engine)


def upload(client, data: bytes, content_type: str = "image/png"):
    return client.post("/verify/document", files={"file": ("doc.png", data, content_type)})


def test_upload_passport_image(client):
    use_engine(FakeEngine(TD3))
    response = upload(client, png_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mrz"]["document_number"] == "L898902C3"
    assert body["mrz"]["date_of_birth"] == "1974-08-12"


def test_rejects_non_image_content_type(client):
    use_engine(FakeEngine(TD3))
    assert upload(client, b"%PDF-1.7", "application/pdf").status_code == 415


def test_rejects_undecodable_image(client):
    use_engine(FakeEngine(TD3))
    assert upload(client, b"definitely not a png").status_code == 400


def test_rejects_oversized_upload(client, monkeypatch):
    use_engine(FakeEngine(TD3))
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1000")
    assert upload(client, png_bytes() + b"\0" * 2000).status_code == 413


def test_engine_not_installed_returns_503(client):
    use_engine(UnavailableEngine())
    response = upload(client, png_bytes())
    assert response.status_code == 503
    assert "Tesseract" in response.json()["detail"]
