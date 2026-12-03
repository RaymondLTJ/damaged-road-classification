"""Image upload endpoint tests (Phase 2 vertical slice).

Inference is mocked so these tests verify validation, persistence, and the
response contract without needing the weights file. The real model is
exercised separately by manual verification.
"""
from __future__ import annotations

import io
import os

from PIL import Image
from sqlalchemy import delete, func, select

from app.core.config import Settings, get_settings
from app.db import get_session_factory
from app.models import Detection, ProcessingJob, Upload
from tests.conftest import image_bytes


def post_image(client, content: bytes, filename: str = "road.jpg",
               mime: str = "image/jpeg", **form):
    return client.post(
        "/api/v1/uploads/image",
        files={"file": (filename, content, mime)},
        data=form,
    )


def _db_counts() -> tuple[int, int, int]:
    session = get_session_factory()()
    try:
        return (
            session.scalar(select(func.count()).select_from(Upload)),
            session.scalar(select(func.count()).select_from(ProcessingJob)),
            session.scalar(select(func.count()).select_from(Detection)),
        )
    finally:
        session.close()


def _cleanup_rows() -> None:
    session = get_session_factory()()
    try:
        session.execute(delete(Detection))
        session.execute(delete(ProcessingJob))
        session.execute(delete(Upload))
        session.commit()
    finally:
        session.close()


def test_image_upload_success_with_mocked_inference(client, app, tmp_path, monkeypatch) -> None:
    # Make model_available true without a real weights file; inference is mocked below.
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(model_path=model_file)

    fake_predictions = [
        {"class_label": "crack", "confidence_score": 0.66,
         "bbox": {"x1": 1.0, "y1": 2.0, "x2": 30.0, "y2": 40.0}},
        {"class_label": "pothole", "confidence_score": 0.9,
         "bbox": {"x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 60.0}},
    ]

    def fake_run_inference(image_path, *, annotated_dest, settings=None):
        annotated_dest.parent.mkdir(parents=True, exist_ok=True)
        annotated_dest.write_bytes(b"annotated-image-bytes")
        return fake_predictions

    monkeypatch.setattr(
        "app.services.image_pipeline.inference.run_inference", fake_run_inference
    )

    response = post_image(
        client, image_bytes(), road_name="Jl. Merdeka", city="Jakarta", latitude=-6.2, notes="depan kantor"
    )
    assert response.status_code == 201, response.text
    body = response.json()

    assert body["status"] == "completed"
    assert body["summary"] == {"total_detections": 2, "crack": 1, "pothole": 1}
    assert body["original_media_url"].startswith("/media/uploads/images/")
    assert body["annotated_media_url"].startswith("/media/results/annotated_images/")

    detections = body["detections"]
    assert len(detections) == 2
    assert {d["class_label"] for d in detections} == {"crack", "pothole"}
    for det in detections:
        assert det["frame_index"] is None  # still image
        assert det["timestamp_seconds"] is None
        assert det["bbox"]["x2"] > det["bbox"]["x1"]
        assert det["bbox"]["y2"] > det["bbox"]["y1"]
        assert 0.0 <= det["confidence_score"] <= 1.0

    # Persisted exactly as stored (docs/DATA_MODEL.md)
    session = get_session_factory()()
    try:
        upload = session.scalar(select(Upload).where(Upload.id == body["upload_id"]))
        assert upload is not None
        assert upload.file_type == "image"
        assert upload.road_name == "Jl. Merdeka"
        assert upload.file_size_bytes > 0

        job = session.scalar(select(ProcessingJob).where(ProcessingJob.id == body["job_id"]))
        assert job is not None
        assert job.status == "completed"
        assert job.progress_percent == 100
        assert job.upload_id == upload.id

        rows = session.scalars(
            select(Detection).where(Detection.job_id == job.id)
        ).all()
        assert len(rows) == 2
    finally:
        session.close()

    # Both media URLs are servable through the controlled media route
    assert client.get(body["original_media_url"]).status_code == 200
    assert client.get(body["annotated_media_url"]).status_code == 200

    _cleanup_rows()


def test_rejects_unsupported_extension(client) -> None:
    before = _db_counts()
    response = post_image(client, b"hello", filename="notes.txt", mime="text/plain")
    assert response.status_code == 415
    error = response.json()["error"]
    assert error["code"] == "UNSUPPORTED_MEDIA_TYPE"
    assert _db_counts() == before


def test_rejects_wrong_mime_type(client) -> None:
    before = _db_counts()
    response = post_image(client, b"%PDF-1.4", filename="road.jpg", mime="application/pdf")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"
    assert _db_counts() == before


def test_rejects_corrupt_image(client) -> None:
    before = _db_counts()
    response = post_image(client, b"definitely not an image", filename="corrupt.jpg",
                          mime="image/jpeg")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_MEDIA_FILE"
    assert _db_counts() == before  # no inference ran, nothing persisted


def test_rejects_oversized_image(client) -> None:
    """Size limit (MAX_IMAGE_SIZE_MB=1) rejects during streaming, no partial file."""
    # Random-noise JPEG is incompressible, so this reliably exceeds 1 MB.
    noise = Image.frombytes("RGB", (1600, 1600), os.urandom(1600 * 1600 * 3))
    buffer = io.BytesIO()
    noise.save(buffer, "JPEG")
    big = buffer.getvalue()
    assert len(big) > 1024 * 1024

    uploads_dir = get_settings().storage_root / "uploads" / "images"
    before_files = set(uploads_dir.glob("*")) if uploads_dir.exists() else set()
    before = _db_counts()

    response = post_image(client, big, filename="big.jpg", mime="image/jpeg")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert _db_counts() == before
    after_files = set(uploads_dir.glob("*")) if uploads_dir.exists() else set()
    assert after_files == before_files  # partial file was deleted


def test_model_unavailable_returns_503(client) -> None:
    """Test env points MODEL_PATH at a missing file — must not fabricate results."""
    before = _db_counts()
    uploads_dir = get_settings().storage_root / "uploads" / "images"
    files_before = set(uploads_dir.glob("*")) if uploads_dir.exists() else set()

    response = post_image(client, image_bytes())
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "MODEL_NOT_AVAILABLE"
    assert _db_counts() == before

    # the saved file is removed again: a rejected request leaves nothing behind
    files_after = set(uploads_dir.glob("*")) if uploads_dir.exists() else set()
    assert files_after == files_before


def test_out_of_range_latitude_is_validation_error(client) -> None:
    response = post_image(client, image_bytes(), latitude="999")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_inference_failure_marks_job_failed(client, app, tmp_path, monkeypatch) -> None:
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(model_path=model_file)

    def boom(image_path, *, annotated_dest, settings=None):
        raise RuntimeError("simulated inference crash")

    monkeypatch.setattr("app.services.image_pipeline.inference.run_inference", boom)

    response = post_image(client, image_bytes())
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "JOB_PROCESSING_FAILED"

    session = get_session_factory()()
    try:
        job = session.scalar(select(ProcessingJob).order_by(ProcessingJob.created_at.desc()).limit(1))
        assert job is not None
        assert job.status == "failed"
        assert job.error_code == "JOB_PROCESSING_FAILED"
        assert job.completed_at is not None
    finally:
        session.close()

    _cleanup_rows()
