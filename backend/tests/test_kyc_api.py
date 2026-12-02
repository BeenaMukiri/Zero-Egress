"""The combined KYC check and the face endpoints."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.api.verify import get_face_match_service, get_ocr_service
from app.main import app
from app.services.face_match.engine import YuNetDetector
from app.services.face_match.service import FaceMatchService
from app.services.ocr.service import OCRService
from tests.helpers import document_png, make_td3
from tests.test_face_match import ID_SIZE, SELFIE_SIZE, FakeDetector, FakeEmbedder, face
from tests.test_ocr_service import FakeEngine

VALID_PASSPORT = make_td3(issuer="IND", nationality="IND")
EXPIRED_PASSPORT = make_td3(issuer="IND", nationality="IND", expiry=date(2020, 1, 1))


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def setup(mrz: str, similarity: float = 0.8, id_faces=None, selfie_faces=None) -> None:
    app.dependency_overrides[get_ocr_service] = lambda: OCRService(FakeEngine(mrz))
    app.dependency_overrides[get_face_match_service] = lambda: FaceMatchService(
        FakeDetector(id_faces if id_faces is not None else [face()],
                     selfie_faces if selfie_faces is not None else [face()]),
        FakeEmbedder(similarity),
    )


def post(client, path: str, *, id_image=None, selfie=None):
    files = {}
    if id_image is not None:
        files["id_image"] = ("id.png", id_image, "image/png")
    if selfie is not None:
        files["selfie"] = ("selfie.png", selfie, "image/png")
    return client.post(path, files=files)


def id_png():
    return document_png(*ID_SIZE)


def selfie_png():
    return document_png(*SELFIE_SIZE)


def kyc(client, **kwargs):
    return post(client, "/verify/kyc", id_image=id_png(), selfie=selfie_png(), **kwargs)


def test_without_liveness_at_best_review(client):
    # Face match alone can be fooled by a photo of the applicant.
    setup(VALID_PASSPORT, similarity=0.8)
    body = kyc(client).json()
    assert body["decision"] == "review"
    assert body["document"]["decision"] == "approved"
    assert body["face"]["status"] == "match"
    assert [r["code"] for r in body["reasons"]] == ["liveness_not_performed"]
    assert body["liveness"] is None


def test_liveness_requirement_can_be_turned_off(client, monkeypatch):
    monkeypatch.setenv("KYC_REQUIRE_LIVENESS", "false")
    setup(VALID_PASSPORT, similarity=0.8)
    body = kyc(client).json()
    assert body["decision"] == "approved"
    assert body["reasons"] == []


def test_face_mismatch_rejects_even_with_valid_document(client):
    setup(VALID_PASSPORT, similarity=0.1)
    body = kyc(client).json()
    assert body["decision"] == "rejected"
    assert body["document"]["decision"] == "approved"
    assert body["reasons"][0]["code"] == "face_mismatch"


def test_expired_document_rejects_even_with_matching_face(client):
    setup(EXPIRED_PASSPORT, similarity=0.9)
    body = kyc(client).json()
    assert body["decision"] == "rejected"
    assert body["face"]["decision"] == "approved"
    assert "expired" in [r["code"] for r in body["reasons"]]


def test_reasons_from_both_checks_are_merged(client):
    setup(make_td3(issuer="IND", nationality="QQQ"), similarity=0.40)
    body = kyc(client).json()
    assert body["decision"] == "review"
    assert {"nationality_unknown", "face_match_uncertain"} <= {r["code"] for r in body["reasons"]}


def test_face_endpoint(client):
    setup(VALID_PASSPORT, similarity=0.8)
    response = post(client, "/verify/face", id_image=id_png(), selfie=selfie_png())
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "match"
    assert body["similarity"] == pytest.approx(0.8)
    assert body["id_face"]["width"] == 150


def test_selfie_is_required(client):
    setup(VALID_PASSPORT)
    assert post(client, "/verify/kyc", id_image=id_png()).status_code == 422


def test_bad_selfie_type_named_in_error(client):
    setup(VALID_PASSPORT)
    response = client.post("/verify/kyc", files={
        "id_image": ("id.png", id_png(), "image/png"),
        "selfie": ("selfie.gif", b"GIF89a", "image/gif"),
    })
    assert response.status_code == 415
    assert "selfie" in response.json()["detail"]


def test_missing_face_model_returns_503(client, tmp_path):
    app.dependency_overrides[get_ocr_service] = lambda: OCRService(FakeEngine(VALID_PASSPORT))
    app.dependency_overrides[get_face_match_service] = lambda: FaceMatchService(
        YuNetDetector(tmp_path / "missing.onnx"), FakeEmbedder(0.8))
    response = kyc(client)
    assert response.status_code == 503
    assert "Face model" in response.json()["detail"]


def test_face_mismatch_on_unreadable_id_is_retake_not_reject(client):
    # Real webcam attempt: passport too small/blurry to read, so its face photo
    # "didn't match". A bad photo must not get the applicant rejected.
    setup("nothing readable", similarity=0.1)
    body = kyc(client).json()
    codes = [r["code"] for r in body["reasons"]]
    assert body["decision"] == "retake"
    assert "face_unclear_id_photo" in codes and "face_mismatch" not in codes
