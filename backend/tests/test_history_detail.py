"""History detail endpoint tests (GET /api/v1/history/{job_id})."""
from __future__ import annotations

from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db import get_session_factory
from app.models import ProcessingJob
from tests.conftest import image_bytes
from tests.test_image_upload import _cleanup_rows, post_image


def _create_completed_job(client, app, tmp_path, monkeypatch) -> str:
    """Upload one image with mocked inference; return the finished job id."""
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(model_path=model_file)

    def fake_run_inference(image_path, *, annotated_dest, settings=None):
        annotated_dest.parent.mkdir(parents=True, exist_ok=True)
        annotated_dest.write_bytes(b"annotated")
        return [
            {
                "class_label": "pothole",
                "confidence_score": 0.8,
                "bbox": {"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0},
            },
        ]

    monkeypatch.setattr(
        "app.services.image_pipeline.inference.run_inference", fake_run_inference
    )
    response = post_image(client, image_bytes(), road_name="Jl. Merdeka", city="Jakarta")
    assert response.status_code == 201, response.text
    return response.json()["job_id"]


def test_history_detail_returns_full_relationships(client, app, tmp_path, monkeypatch) -> None:
    job_id = _create_completed_job(client, app, tmp_path, monkeypatch)

    response = client.get(f"/api/v1/history/{job_id}")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["job_id"] == job_id
    assert body["status"] == "completed"
    assert body["progress_percent"] == 100
    assert body["error"] is None
    assert body["summary"] == {"total_detections": 1, "crack": 0, "pothole": 1}

    upload = body["upload"]
    assert upload["file_type"] == "image"
    assert upload["road_name"] == "Jl. Merdeka"
    assert upload["city"] == "Jakarta"
    assert upload["original_filename"] == "road.jpg"

    assert body["original_media_url"].startswith("/media/uploads/images/")
    assert body["annotated_media_url"].startswith("/media/results/annotated_images/")

    detections = body["detections"]
    assert len(detections) == 1
    assert detections[0]["class_label"] == "pothole"
    assert detections[0]["frame_index"] is None

    # safe media only: never leak absolute machine paths (API contract section 4)
    assert str(get_settings().storage_root) not in response.text

    _cleanup_rows()


def test_history_detail_unknown_job_is_404(client) -> None:
    response = client.get("/api/v1/history/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


def test_history_detail_failed_job_surfaces_error(client, app, tmp_path, monkeypatch) -> None:
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(model_path=model_file)

    def boom(image_path, *, annotated_dest, settings=None):
        raise RuntimeError("simulated inference crash")

    monkeypatch.setattr("app.services.image_pipeline.inference.run_inference", boom)

    response = post_image(client, image_bytes())
    assert response.status_code == 500

    # the sync 500 response has no job id — look up the failed job in the DB
    session = get_session_factory()()
    try:
        job_id = session.scalar(
            select(ProcessingJob.id)
            .where(ProcessingJob.status == "failed")
            .order_by(ProcessingJob.created_at.desc())
            .limit(1)
        )
    finally:
        session.close()
    assert job_id is not None

    detail = client.get(f"/api/v1/history/{job_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["status"] == "failed"
    assert body["error"]["code"] == "JOB_PROCESSING_FAILED"
    assert body["error"]["message"]
    assert body["annotated_media_url"] is None  # nothing was annotated
    assert body["summary"]["total_detections"] == 0

    _cleanup_rows()
