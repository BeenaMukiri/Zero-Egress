from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_reports_guard_active():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "egress_guard": True, "demo": False}


def test_cdn_docs_pages_disabled():
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
