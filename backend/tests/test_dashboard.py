"""Dashboard endpoint tests (Day 6 / FR-015)."""
from __future__ import annotations

from app.core.config import get_settings
from tests.test_history_list_csv import _seed_job
from tests.test_image_upload import _cleanup_rows


def test_dashboard_empty(client) -> None:
    response = client.get("/api/v1/dashboard")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["uploads"] == 0
    assert body["jobs_completed"] == 0
    assert body["jobs_failed"] == 0
    assert body["crack_detections"] == 0
    assert body["pothole_detections"] == 0
    assert body["latest_jobs"] == []

    _cleanup_rows()


def test_dashboard_counts_and_latest_jobs(client) -> None:
    first = _seed_job(
        file_type="image",
        status="completed",
        detections=[("crack", 0.5), ("pothole", 0.9)],
    )
    second = _seed_job(
        file_type="video",
        status="failed",
        detections=[("crack", 0.4)],
    )

    response = client.get("/api/v1/dashboard")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["uploads"] == 2
    assert body["jobs_completed"] == 1
    assert body["jobs_failed"] == 1
    assert body["crack_detections"] == 2
    assert body["pothole_detections"] == 1

    # newest first, with summaries and upload info attached
    assert [item["job_id"] for item in body["latest_jobs"]] == [second, first]
    assert body["latest_jobs"][0]["summary"] == {
        "total_detections": 1,
        "crack": 1,
        "pothole": 0,
    }
    assert body["latest_jobs"][0]["upload"]["file_type"] == "video"
    assert body["latest_jobs"][0]["error"]["code"] == "JOB_PROCESSING_FAILED"

    # never leak absolute machine paths
    assert str(get_settings().storage_root) not in response.text

    _cleanup_rows()


def test_dashboard_latest_jobs_capped(client) -> None:
    for _ in range(7):
        _seed_job()

    body = client.get("/api/v1/dashboard").json()
    assert len(body["latest_jobs"]) == 5  # dashboard shows at most 5
    assert body["uploads"] == 7  # but counts cover everything

    _cleanup_rows()
