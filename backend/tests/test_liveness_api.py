"""Liveness endpoints and the full KYC check with liveness, over HTTP."""

from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.verify import get_challenge_store, get_face_match_service, get_ocr_service
from app.main import app
from app.services.face_match.service import FaceMatchService
from app.services.liveness.challenge import ChallengeStore
from app.services.ocr.service import OCRService
from tests.helpers import document_png, make_td3
from tests.test_liveness import APPLICANT, OTHER, face_with_turn
from tests.test_ocr_service import FakeEngine

PASSPORT = make_td3(issuer="IND", nationality="IND")

# Each test image has its own size, so the fake can recognise it after upload.
ID = (900, 560)
SELFIE = (600, 800)
POSES = {"look_straight": ((610, 800), 0.01), "turn_left": ((620, 800), 0.35),
         "turn_right": ((630, 800), -0.35)}
STRANGER = (640, 800)


class ShapeScene:
    def __init__(self):
        self.faces = {(h, w): [face_with_turn(0.0)] for w, h in (ID, SELFIE)}
        self.faces[(STRANGER[1], STRANGER[0])] = [face_with_turn(0.01)]
        for (w, h), ratio in POSES.values():
            self.faces[(h, w)] = [face_with_turn(ratio)]

    def detect(self, image):
        return self.faces.get(image.shape[:2], [])

    def embed(self, image, face):
        return OTHER if image.shape[:2] == (STRANGER[1], STRANGER[0]) else APPLICANT


@pytest.fixture
def client():
    store = ChallengeStore()
    scene = ShapeScene()
    app.dependency_overrides[get_ocr_service] = lambda: OCRService(FakeEngine(PASSPORT))
    app.dependency_overrides[get_face_match_service] = lambda: FaceMatchService(scene, scene)
    app.dependency_overrides[get_challenge_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def png(size):
    return document_png(*size)


def challenge(client):
    return client.post("/liveness/challenge").json()


def frame_files(steps, override=None):
    override = override or {}
    return [("liveness_frames", (f"f{i}.png", png(override.get(i, POSES[s][0])), "image/png"))
            for i, s in enumerate(steps)]


def kyc(client, data=None, frames=()):
    files = [("id_image", ("id.png", png(ID), "image/png")),
             ("selfie", ("selfie.png", png(SELFIE), "image/png")), *frames]
    return client.post("/verify/kyc", data=data or {}, files=files)


def test_challenge_endpoint(client):
    c = challenge(client)
    assert len(c["challenge_id"]) >= 20
    assert c["steps"][0] == c["steps"][-1] == "look_straight"
    assert set(c["steps"][1:3]) == {"turn_left", "turn_right"}
    assert len(c["instructions"]) == 4
    assert datetime.fromisoformat(c["expires_at"]) > datetime.now(timezone.utc)


def test_full_kyc_with_liveness_approved(client):
    c = challenge(client)
    response = kyc(client, {"challenge_id": c["challenge_id"]}, frame_files(c["steps"]))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"] == "approved", body["reasons"]
    assert body["liveness"]["decision"] == "approved"
    assert [s["step"] for s in body["liveness"]["steps"]] == c["steps"]


def test_full_kyc_with_someone_else_doing_liveness_rejected(client):
    c = challenge(client)
    body = kyc(client, {"challenge_id": c["challenge_id"]}, frame_files(c["steps"], {0: STRANGER})).json()
    assert body["decision"] == "rejected"
    assert "liveness_different_person" in [r["code"] for r in body["reasons"]]


def test_challenge_id_without_frames_refused(client):
    c = challenge(client)
    assert kyc(client, {"challenge_id": c["challenge_id"]}).status_code == 422


def test_liveness_verify_endpoint(client):
    c = challenge(client)
    files = [("frames", f[1]) for f in frame_files(c["steps"])]
    files.append(("selfie", ("selfie.png", png(SELFIE), "image/png")))
    body = client.post("/liveness/verify", data={"challenge_id": c["challenge_id"]}, files=files).json()
    assert body["decision"] == "approved", body["reasons"]
    assert all(s["pose_ok"] for s in body["steps"])
    assert np.isclose(body["steps"][1]["nose_offset"], POSES[c["steps"][1]][1], atol=0.01)
