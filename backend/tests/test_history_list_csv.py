"""History list and CSV export tests (Day 5 / Phase 4)."""
from __future__ import annotations

import csv
import io
import uuid

from app.core.config import get_settings
from app.db import get_session_factory
from app.models import Detection, ProcessingJob, Upload, utcnow
from app.routes.reports import CSV_COLUMNS
from tests.test_history_detail import _create_completed_job
from tests.test_image_upload import _cleanup_rows


def _seed_job(
    *, file_type: str = "image", status: str = "completed", detections=()
) -> str:
    """Insert an upload + job (+ detections) directly; returns the job id."""
    session = get_session_factory()()
    try:
        upload = Upload(
            original_filename="seed.mp4" if file_type == "video" else "seed.jpg",
            stored_filename="seed-stored",
            file_type=file_type,
            mime_type="video/mp4" if file_type == "video" else "image/jpeg",
            file_path=(
                "uploads/videos/seed.mp4" if file_type == "video" else "uploads/images/seed.jpg"
            ),
            file_size_bytes=123,
            road_name="Jl. Seed",
        )
        session.add(upload)
        session.flush()
        job = ProcessingJob(
            id=str(uuid.uuid4()),
            upload_id=upload.id,
            status=status,
            progress_percent=100 if status == "completed" else 0,
            confidence_threshold=0.25,
            model_name="best.pt",
            completed_at=utcnow() if status in ("completed", "failed") else None,
            error_code="JOB_PROCESSING_FAILED" if status == "failed" else None,
            error_message="seeded failure" if status == "failed" else None,
        )
        session.add(job)
        session.flush()
        for label, confidence in detections:
            session.add(
                Detection(
                    job_id=job.id,
                    class_label=label,
                    confidence_score=confidence,
                    bbox_x1=1.0,
                    bbox_y1=2.0,
                    bbox_x2=3.0,
                    bbox_y2=4.0,
                )
            )
        session.commit()
        return job.id
    finally:
        session.close()


def test_history_list_returns_items_with_summaries(client, app, tmp_path, monkeypatch) -> None:
    job_id = _create_completed_job(client, app, tmp_path, monkeypatch)

    response = client.get("/api/v1/history")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["total"] >= 1
    match = next(item for item in body["items"] if item["job_id"] == job_id)
    assert match["status"] == "completed"
    assert match["summary"] == {"total_detections": 1, "crack": 0, "pothole": 1}
    assert match["upload"]["original_filename"] == "road.jpg"
    assert match["upload"]["file_type"] == "image"
    assert match["error"] is None

    # safe media only: never leak absolute machine paths
    assert str(get_settings().storage_root) not in response.text

    _cleanup_rows()


def test_history_list_filters(client) -> None:
    _seed_job(file_type="image", status="completed")
    _seed_job(file_type="video", status="completed")
    _seed_job(file_type="image", status="failed")

    videos = client.get("/api/v1/history", params={"file_type": "video"}).json()
    assert videos["total"] == 1
    assert videos["items"][0]["upload"]["file_type"] == "video"

    failed = client.get("/api/v1/history", params={"status": "failed"}).json()
    assert failed["total"] == 1
    assert failed["items"][0]["status"] == "failed"
    assert failed["items"][0]["error"]["code"] == "JOB_PROCESSING_FAILED"

    # invalid filter value -> 422 with the standard error envelope
    bad = client.get("/api/v1/history", params={"file_type": "audio"})
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "VALIDATION_ERROR"

    _cleanup_rows()


def test_history_list_class_filter(client) -> None:
    crack_job = _seed_job(detections=[("crack", 0.5)])
    pothole_job = _seed_job(detections=[("pothole", 0.9)])

    cracks = client.get("/api/v1/history", params={"class_label": "crack"}).json()
    assert cracks["total"] == 1
    assert cracks["items"][0]["job_id"] == crack_job
    assert cracks["items"][0]["summary"]["crack"] == 1

    potholes = client.get("/api/v1/history", params={"class_label": "pothole"}).json()
    assert potholes["total"] == 1
    assert potholes["items"][0]["job_id"] == pothole_job

    _cleanup_rows()


def test_csv_export_contains_detection_rows(client, app, tmp_path, monkeypatch) -> None:
    _create_completed_job(client, app, tmp_path, monkeypatch)

    response = client.get("/api/v1/reports/detections.csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == 'attachment; filename="detections.csv"'

    reader = csv.reader(io.StringIO(response.text))
    rows = list(reader)
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 2  # header + one detection

    row = dict(zip(CSV_COLUMNS, rows[1]))
    assert row["original_filename"] == "road.jpg"
    assert row["file_type"] == "image"
    assert row["road_name"] == "Jl. Merdeka"
    assert row["class_label"] == "pothole"
    assert float(row["confidence_score"]) == 0.8
    assert (row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]) == (
        "1.0", "2.0", "3.0", "4.0",
    )
    assert row["frame_index"] == "" and row["timestamp_seconds"] == ""

    # never expose absolute machine paths in exports (REQUIREMENTS.md section 5)
    assert str(get_settings().storage_root) not in response.text

    _cleanup_rows()


def test_csv_export_job_filter_and_empty_result(client) -> None:
    job_a = _seed_job(detections=[("crack", 0.5), ("pothole", 0.9)])
    job_b = _seed_job(detections=[("crack", 0.4)])

    response_b = client.get("/api/v1/reports/detections.csv", params={"job_id": job_b})
    rows_b = list(csv.reader(io.StringIO(response_b.text)))
    assert len(rows_b) == 2  # header + job_b's single detection
    assert rows_b[1][0] == job_b

    response_a = client.get("/api/v1/reports/detections.csv", params={"job_id": job_a})
    rows_a = list(csv.reader(io.StringIO(response_a.text)))
    assert len(rows_a) == 3  # two detections

    # unknown job -> header only, still 200
    empty = client.get("/api/v1/reports/detections.csv", params={"job_id": "nope"})
    assert empty.status_code == 200
    assert list(csv.reader(io.StringIO(empty.text))) == [CSV_COLUMNS]

    _cleanup_rows()
