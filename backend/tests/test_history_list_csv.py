"""History list and CSV export tests (Day 5 / Phase 4)."""
from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime

from app.core.config import get_settings
from app.db import get_session_factory
from app.models import Detection, ProcessingJob, Upload, utcnow
from app.routes.reports import CSV_COLUMNS
from tests.test_history_detail import _create_completed_job
from tests.test_image_upload import _cleanup_rows


def _seed_job(
    *,
    file_type: str = "image",
    status: str = "completed",
    detections=(),
    original_filename: str | None = None,
    road_name: str | None = "Jl. Seed",
    city: str | None = None,
    created_at: datetime | None = None,
) -> str:
    """Insert an upload + job (+ detections) directly; returns the job id."""
    session = get_session_factory()()
    try:
        upload = Upload(
            original_filename=original_filename
            or ("seed.mp4" if file_type == "video" else "seed.jpg"),
            stored_filename="seed-stored",
            file_type=file_type,
            mime_type="video/mp4" if file_type == "video" else "image/jpeg",
            file_path=(
                "uploads/videos/seed.mp4" if file_type == "video" else "uploads/images/seed.jpg"
            ),
            file_size_bytes=123,
            road_name=road_name,
            city=city,
            created_at=created_at or utcnow(),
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


def test_csv_export_disarms_spreadsheet_formulas(client) -> None:
    """User text must never be evaluated as a formula when the CSV is opened."""
    _seed_job(
        detections=[("crack", 0.5)],
        original_filename='=cmd|" /c calc"!A1',
        road_name="+SUM(1+1)",
        city="@importdata(",
    )

    response = client.get("/api/v1/reports/detections.csv")
    assert response.status_code == 200
    rows = list(csv.reader(io.StringIO(response.text)))
    row = dict(zip(CSV_COLUMNS, rows[1]))

    # each dangerous cell is prefixed with a quote so spreadsheets keep it literal
    assert row["original_filename"] == """'=cmd|" /c calc"!A1"""
    assert row["road_name"] == "'+SUM(1+1)"
    assert row["city"] == "'@importdata("

    # ordinary values are untouched
    assert row["class_label"] == "crack"
    assert float(row["confidence_score"]) == 0.5
    assert row["job_status"] == "completed"

    _cleanup_rows()


def test_csv_safe_helper_only_touches_dangerous_strings() -> None:
    """Guard the helper directly so a future refactor cannot quietly drop it."""
    from app.routes.reports import _csv_safe

    assert _csv_safe("Jl. Merdeka") == "Jl. Merdeka"
    assert _csv_safe("") == ""
    assert _csv_safe(0.8) == 0.8
    assert _csv_safe(None) is None
    assert _csv_safe("=1+1") == "'=1+1"
    assert _csv_safe("-2") == "'-2"
    assert _csv_safe("\tcmd") == "'\tcmd"


def test_date_filter_uses_local_calendar_days(client) -> None:
    """A run made just after local midnight must count as "today"."""
    from datetime import timedelta

    from app.core.timeutil import local_day_start_utc

    today = datetime.now().date()
    created = local_day_start_utc(today) + timedelta(minutes=30)  # 00:30 local
    job_id = _seed_job(detections=[("crack", 0.5)], created_at=created)

    same_day = client.get(
        "/api/v1/history",
        params={"date_from": today.isoformat(), "date_to": today.isoformat()},
    ).json()
    assert job_id in {item["job_id"] for item in same_day["items"]}

    yesterday = today - timedelta(days=1)
    previous = client.get(
        "/api/v1/history",
        params={"date_from": yesterday.isoformat(), "date_to": yesterday.isoformat()},
    ).json()
    assert job_id not in {item["job_id"] for item in previous["items"]}

    # the CSV export shares the same boundary logic
    rows = list(
        csv.reader(
            io.StringIO(
                client.get(
                    "/api/v1/reports/detections.csv",
                    params={"date_from": today.isoformat(), "date_to": today.isoformat()},
                ).text
            )
        )
    )
    assert [row[0] for row in rows[1:]] == [job_id]

    _cleanup_rows()


def test_local_day_start_converts_local_midnight_to_utc() -> None:
    from datetime import date, timezone

    from app.core.timeutil import local_day_start_utc

    start = local_day_start_utc(date(2026, 12, 6))
    assert start.tzinfo == timezone.utc
    assert start == datetime(2026, 12, 6, 0, 0).astimezone().astimezone(timezone.utc)


def test_history_timestamps_are_marked_as_utc(client) -> None:
    """Offset-less timestamps would be read by the browser as local time."""
    from datetime import timezone

    job_id = _seed_job(detections=[("crack", 0.5)])
    item = next(
        item for item in client.get("/api/v1/history").json()["items"]
        if item["job_id"] == job_id
    )
    parsed = datetime.fromisoformat(item["created_at"].replace("Z", "+00:00"))
    assert parsed.utcoffset() == timezone.utc.utcoffset(None)

    detail = client.get(f"/api/v1/history/{job_id}").json()
    assert datetime.fromisoformat(
        detail["created_at"].replace("Z", "+00:00")
    ).utcoffset() == timezone.utc.utcoffset(None)

    _cleanup_rows()
