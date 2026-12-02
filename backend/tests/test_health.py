"""Health endpoint and media-serving tests (error envelope + containment)."""
from __future__ import annotations


def test_health_reports_ok_and_model_status(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    # The test environment points MODEL_PATH at a file that does not exist,
    # so the API must report the model as unavailable rather than pretend.
    assert body["model_available"] is False
    assert body["model_name"] == "best.pt"


def test_media_missing_file_returns_error_envelope(client) -> None:
    response = client.get("/media/uploads/images/does-not-exist.jpg")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "NOT_FOUND"


def test_media_rejects_traversal(client) -> None:
    # %2e%2e decodes to ".."; the storage service must reject it.
    response = client.get("/media/%2e%2e/%2e%2e/secret.txt")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "STORAGE_ERROR"


def test_unknown_route_uses_error_envelope(client) -> None:
    response = client.get("/definitely-not-a-route")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
