import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.verify import get_audit_log, get_challenge_store, get_face_match_service, get_ocr_service
from app.core.audit import GENESIS_HASH, AuditLog, verify_chain
from app.main import app
from app.services.face_match.service import FaceMatchService
from app.services.liveness.challenge import ChallengeStore
from app.services.ocr.service import OCRService
from tests.helpers import document_png, make_td3
from tests.test_liveness_api import ID, POSES, SELFIE, ShapeScene
from tests.test_ocr_service import FakeEngine

ROOT = Path(__file__).resolve().parents[2]


# --- Hash chain ---------------------------------------------------------------

def write_entries(path, n=3):
    log = AuditLog(path)
    return [log.record("test", f"id{i}", {"decision": "approved", "n": i}) for i in range(n)]


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_entries_are_chained(tmp_path):
    entries = write_entries(tmp_path / "a.jsonl")
    assert entries[0]["prev_hash"] == GENESIS_HASH
    assert entries[1]["prev_hash"] == entries[0]["hash"]
    assert [e["seq"] for e in entries] == [1, 2, 3]
    report = verify_chain(tmp_path / "a.jsonl")
    assert report.ok and report.entries == 3 and report.last_hash == entries[-1]["hash"]


def test_chain_continues_after_restart(tmp_path):
    path = tmp_path / "a.jsonl"
    first = write_entries(path, 2)
    nxt = AuditLog(path).record("test", "later", {})  # new process, same file
    assert nxt["seq"] == 3 and nxt["prev_hash"] == first[-1]["hash"]
    assert verify_chain(path).ok


def test_edited_entry_detected(tmp_path):
    path = tmp_path / "a.jsonl"
    write_entries(path)
    rows = lines(path)
    rows[1] = rows[1].replace('"approved"', '"rejected"')  # someone changes a past decision
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    report = verify_chain(path)
    assert not report.ok and report.line == 2 and "changed" in report.problem


def test_deleted_entry_detected(tmp_path):
    path = tmp_path / "a.jsonl"
    write_entries(path)
    rows = lines(path)
    path.write_text("\n".join([rows[0], rows[2]]) + "\n", encoding="utf-8")
    report = verify_chain(path)
    assert not report.ok and report.line == 2 and "chain broken" in report.problem


def test_reordered_entries_detected(tmp_path):
    path = tmp_path / "a.jsonl"
    write_entries(path)
    rows = lines(path)
    path.write_text("\n".join([rows[1], rows[0], rows[2]]) + "\n", encoding="utf-8")
    assert not verify_chain(path).ok


def test_garbage_line_detected_and_logging_continues(tmp_path):
    path = tmp_path / "a.jsonl"
    write_entries(path, 2)
    with path.open("a", encoding="utf-8") as f:
        f.write("not json\n")
    AuditLog(path).record("test", "after", {})  # the app keeps working
    report = verify_chain(path)
    assert not report.ok and report.line == 3


def test_verify_script(tmp_path):
    path = tmp_path / "a.jsonl"
    entries = write_entries(path)
    script = ROOT / "scripts" / "verify_audit_log.py"
    ok = subprocess.run([sys.executable, str(script), str(path), "--anchor", entries[0]["hash"]],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "Intact: 3 entries" in ok.stdout and "Anchor found" in ok.stdout
    missing = subprocess.run([sys.executable, str(script), str(path), "--anchor", "f" * 64],
                             capture_output=True, text=True)
    assert missing.returncode == 1 and "anchor hash is not in this log" in missing.stdout


# --- API logging ----------------------------------------------------------------

# Distinctive made-up personal data: none of it may appear in the log.
SURNAME, GIVEN, NUMBER = "ZYXWVUTSR", "QWERTYPOI", "Q9876543"
DOB, EXPIRY = date(1987, 11, 23), date(2020, 1, 1)  # expired: its message contains the date
PASSPORT = make_td3(surname=SURNAME, given_names=GIVEN, document_number=NUMBER, issuer="FRA",
                    nationality="FRA", date_of_birth=DOB, expiry=EXPIRY)
# Long enough not to turn up in scores by chance (a bare "1987" could be a blur score).
PERSONAL_VALUES = [SURNAME, GIVEN, NUMBER, "FRA", "871123", "2020-01-01", "200101", "1987-11-23"]


@pytest.fixture
def client(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    scene = ShapeScene()
    store = ChallengeStore()
    app.dependency_overrides[get_ocr_service] = lambda: OCRService(FakeEngine(PASSPORT))
    app.dependency_overrides[get_face_match_service] = lambda: FaceMatchService(scene, scene)
    app.dependency_overrides[get_challenge_store] = lambda: store
    app.dependency_overrides[get_audit_log] = lambda: log
    yield TestClient(app), log.path
    app.dependency_overrides.clear()


def full_kyc(client):
    c = client.post("/liveness/challenge").json()
    files = [("id_image", ("id.png", document_png(*ID), "image/png")),
             ("selfie", ("s.png", document_png(*SELFIE), "image/png"))]
    files += [("liveness_frames", (f"f{i}.png", document_png(*POSES[s][0]), "image/png"))
              for i, s in enumerate(c["steps"])]
    return client.post("/verify/kyc", data={"challenge_id": c["challenge_id"]}, files=files)


def test_kyc_check_logged_with_matching_check_id(client):
    http, path = client
    body = full_kyc(http).json()
    entries = [json.loads(l) for l in lines(path)]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["event"] == "kyc" and entry["check_id"] == body["check_id"]
    assert entry["data"]["decision"] == body["decision"] == "rejected"  # expired
    assert {"code": "expired", "outcome": "rejected"} in entry["data"]["reasons"]
    assert entry["data"]["document"]["ocr"]["checks"]["document_number"] is True
    assert len(entry["data"]["liveness"]["steps"]) == 4
    assert verify_chain(path).ok


def test_no_personal_data_in_log(client):
    http, path = client
    body = full_kyc(http).json()
    # The response itself does contain the personal data (it's for the applicant)...
    response_text = json.dumps(body)
    assert SURNAME in response_text and NUMBER in response_text
    # ...but the log must not, nor any reason message (messages can contain values).
    # Search everything except the random hashes and ids, whose hex digits could
    # contain a short value by chance.
    entries = [json.loads(l) for l in lines(path)]
    raw = json.dumps([{k: v for k, v in e.items() if k not in ("hash", "prev_hash", "check_id")}
                      for e in entries])
    for value in PERSONAL_VALUES:
        assert value not in raw, f"personal value {value!r} leaked into the audit log"
    for reason in body["reasons"]:
        assert reason["message"] not in raw


def test_document_and_face_endpoints_logged(client):
    http, path = client
    doc = http.post("/verify/document", files={"file": ("id.png", document_png(*ID), "image/png")}).json()
    face = http.post("/verify/face", files={"id_image": ("id.png", document_png(*ID), "image/png"),
                                            "selfie": ("s.png", document_png(*SELFIE), "image/png")}).json()
    entries = [json.loads(l) for l in lines(path)]
    assert [(e["event"], e["check_id"]) for e in entries] == [("document", doc["check_id"]),
                                                               ("face", face["check_id"])]
    assert verify_chain(path).ok


def test_failed_check_logged_as_error(client):
    http, path = client
    response = http.post("/verify/document", files={"file": ("id.png", b"not an image", "image/png")})
    assert response.status_code == 400
    entry = json.loads(lines(path)[-1])
    assert entry["data"] == {"outcome": "error", "http_status": 400, "error": "InvalidImageError"}


def test_audit_log_can_be_disabled(monkeypatch):
    monkeypatch.setenv("AUDIT_LOG_ENABLED", "false")
    get_audit_log.cache_clear()
    try:
        assert get_audit_log() is None
    finally:
        monkeypatch.undo()
        get_audit_log.cache_clear()
