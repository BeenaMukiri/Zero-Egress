import pytest
from fastapi.testclient import TestClient

from app.api.verify import get_ocr_service
from app.main import app
from app.services.ocr.engine import OCREngineUnavailable
from app.services.ocr.service import OCRService
from tests.helpers import document_png, make_td3
from tests.test_ocr_service import FakeEngine

INDIAN_PASSPORT = make_td3(issuer="IND", nationality="IND", surname="SHARMA", given_names="PRIYA",
                           document_number="N1234567")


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


def test_valid_passport_approved(client):
    use_engine(FakeEngine(INDIAN_PASSPORT))
    response = upload(client, document_png())
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "approved"
    assert body["reasons"] == []
    assert body["ocr"]["status"] == "ok"
    assert body["ocr"]["mrz"]["surname"] == "SHARMA"
    assert body["ocr"]["mrz"]["document_number"] == "N1234567"
    assert body["ocr"]["mrz"]["date_of_birth"] == "1974-08-12"
    assert set(body["quality"]) == {"width", "height", "blur_score", "glare_fraction", "brightness"}


def test_specimen_document_not_approved_by_default(client):
    use_engine(FakeEngine(make_td3()))  # fictional "UTO" state
    body = upload(client, document_png()).json()
    assert body["decision"] == "review"
    assert body["reasons"][0]["code"] == "issuing_country_unknown"


def test_specimen_allowed_by_setting(client, monkeypatch):
    monkeypatch.setenv("KYC_ALLOW_SPECIMEN", "true")
    use_engine(FakeEngine(make_td3()))
    assert upload(client, document_png()).json()["decision"] == "approved"


def test_overexposed_unreadable_image_asks_for_retake(client):
    use_engine(FakeEngine("nothing"))
    body = upload(client, document_png(brightness=255)).json()
    assert body["decision"] == "retake"
    assert {"mrz_not_found", "glare"} <= {r["code"] for r in body["reasons"]}


def test_rejects_non_image_content_type(client):
    use_engine(FakeEngine(INDIAN_PASSPORT))
    assert upload(client, b"%PDF-1.7", "application/pdf").status_code == 415


def test_rejects_undecodable_image(client):
    use_engine(FakeEngine(INDIAN_PASSPORT))
    assert upload(client, b"definitely not a png").status_code == 400


def test_rejects_oversized_upload(client, monkeypatch):
    use_engine(FakeEngine(INDIAN_PASSPORT))
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1000")
    assert upload(client, document_png() + b"\0" * 2000).status_code == 413


def test_engine_not_installed_returns_503(client):
    use_engine(UnavailableEngine())
    response = upload(client, document_png())
    assert response.status_code == 503
    assert "Tesseract" in response.json()["detail"]
