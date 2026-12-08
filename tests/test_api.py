from fastapi.testclient import TestClient

from src.api.main import app


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_search_rejects_empty_query():
    client = TestClient(app)
    response = client.get("/search?q=")
    assert response.status_code == 422
