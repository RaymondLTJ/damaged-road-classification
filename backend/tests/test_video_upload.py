"""Video upload and background job tests (Phase 3 / Day 4).

Inference is mocked so these tests verify validation, the async job
lifecycle, frame sampling, and persistence without needing weights.
"""
from __future__ import annotations

import os
import time

from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db import get_session_factory
from app.models import Detection, ProcessingJob
from tests.conftest import video_bytes, webm_bytes
from tests.test_image_upload import _cleanup_rows, _db_counts


def post_video(client, content: bytes, filename: str = "clip.mp4",
               mime: str = "video/mp4", **form):
    return client.post(
        "/api/v1/uploads/video",
        files={"file": (filename, content, mime)},
        data=form,
    )


def _override_model(app, tmp_path) -> None:
    """Make model_available true without real weights; inference is mocked."""
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(model_path=model_file)


def _mock_inference(monkeypatch) -> None:
    def fake(source, *, annotated_dest, settings=None):
        annotated_dest.parent.mkdir(parents=True, exist_ok=True)
        annotated_dest.write_bytes(b"annotated-frame")
        return [
            {
                "class_label": "pothole",
                "confidence_score": 0.7,
                "bbox": {"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0},
            },
        ]

    monkeypatch.setattr("app.services.video_worker.inference.run_inference", fake)


def _poll_terminal(client, job_id: str, timeout: float = 20.0) -> dict:
    """Poll GET /jobs/{id} until the worker finishes (it runs async)."""
    deadline = time.time() + timeout
    while True:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in ("completed", "failed"):
            return body
        if time.time() > deadline:
            raise AssertionError(f"job did not reach a terminal state: {body}")
        time.sleep(0.05)


def test_video_upload_completes_with_mocked_inference(client, app, tmp_path, monkeypatch) -> None:
    _override_model(app, tmp_path)
    _mock_inference(monkeypatch)

    response = post_video(client, video_bytes(), road_name="Jl. Video Test")
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "queued"
    job_id = body["job_id"]

    # 16 frames at 8 fps with the default 1.0 s interval -> frames 0 and 8
    status = _poll_terminal(client, job_id)
    assert status["status"] == "completed", status
    assert status["progress_percent"] == 100
    assert status["processed_frames"] == 2
    assert status["total_frames"] == 2
    assert status["summary"] == {"total_detections": 2, "crack": 0, "pothole": 2}
    assert status["error"] is None

    session = get_session_factory()()
    try:
        job = session.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))
        assert job.status == "completed"
        assert job.sampling_interval_seconds == 1.0
        assert job.upload.file_type == "video"
        assert job.upload.road_name == "Jl. Video Test"

        rows = session.scalars(
            select(Detection)
            .where(Detection.job_id == job_id)
            .order_by(Detection.frame_index)
        ).all()
        assert [row.frame_index for row in rows] == [0, 8]
        assert rows[0].timestamp_seconds == 0.0
        assert rows[1].timestamp_seconds == 1.0  # frame 8 / 8 fps
        for row in rows:
            assert row.snapshot_path.startswith("results/annotated_frames/")
            snapshot = get_settings().storage_root / row.snapshot_path
            assert snapshot.is_file()
    finally:
        session.close()

    # The playback overlay scales boxes from processed-frame pixels onto the
    # original video, so the detail endpoint must expose that frame size.
    detail = client.get(f"/api/v1/history/{job_id}")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["frame_width"] == 64
    assert body["frame_height"] == 64

    _cleanup_rows()


def test_webm_upload_completes_with_mocked_inference(
    client, app, tmp_path, monkeypatch
) -> None:
    """WebM is accepted only because this OpenCV build decodes VP8/VP9."""
    _override_model(app, tmp_path)
    _mock_inference(monkeypatch)

    response = post_video(client, webm_bytes(), filename="clip.webm", mime="video/webm")
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]

    status = _poll_terminal(client, job_id)
    assert status["status"] == "completed", status
    assert status["progress_percent"] == 100
    assert status["processed_frames"] == 2
    assert status["summary"] == {"total_detections": 2, "crack": 0, "pothole": 2}
    assert status["error"] is None

    session = get_session_factory()()
    try:
        job = session.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))
        assert job.upload.mime_type == "video/webm"
        assert job.upload.stored_filename.endswith(".webm")
    finally:
        session.close()

    _cleanup_rows()


def test_video_records_resized_frame_size(client, app, tmp_path, monkeypatch) -> None:
    """Boxes live in the resized frame's space, so the recorded size must match."""
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(
        model_path=model_file, video_max_side=32
    )
    _mock_inference(monkeypatch)

    # The fixture video is 64x64; video_max_side=32 forces a downscale.
    response = post_video(client, video_bytes())
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert _poll_terminal(client, job_id)["status"] == "completed"

    detail = client.get(f"/api/v1/history/{job_id}").json()
    assert (detail["frame_width"], detail["frame_height"]) == (32, 32)

    _cleanup_rows()


def test_corrupt_video_marks_job_failed(client, app, tmp_path) -> None:
    """Corrupt MP4: accepted at upload, then failed by the worker (contract §5)."""
    _override_model(app, tmp_path)

    response = post_video(client, b"this is definitely not a video")
    assert response.status_code == 202, response.text

    status = _poll_terminal(client, response.json()["job_id"])
    assert status["status"] == "failed"
    assert status["error"]["code"] == "INVALID_MEDIA_FILE"
    assert status["error"]["message"]
    assert status["summary"]["total_detections"] == 0

    _cleanup_rows()


def test_rejects_video_over_duration_limit(client, app, tmp_path) -> None:
    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"stub")
    app.dependency_overrides[get_settings] = lambda: Settings(
        model_path=model_file, max_video_duration_seconds=1
    )
    before = _db_counts()
    videos_dir = get_settings().storage_root / "uploads" / "videos"
    files_before = set(videos_dir.glob("*")) if videos_dir.exists() else set()

    response = post_video(client, video_bytes(seconds=3.0))  # 3 s > 1 s limit
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_PARAMETER"
    assert _db_counts() == before
    files_after = set(videos_dir.glob("*")) if videos_dir.exists() else set()
    assert files_after == files_before  # saved file was discarded


def test_rejects_oversized_video(client) -> None:
    """Size limit (MAX_VIDEO_SIZE_MB=1) rejects during streaming, no partial file."""
    before = _db_counts()
    videos_dir = get_settings().storage_root / "uploads" / "videos"
    files_before = set(videos_dir.glob("*")) if videos_dir.exists() else set()

    response = post_video(client, os.urandom(1024 * 1024 + 1))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert _db_counts() == before
    files_after = set(videos_dir.glob("*")) if videos_dir.exists() else set()
    assert files_after == files_before


def test_rejects_wrong_extension_and_mime(client) -> None:
    before = _db_counts()
    r1 = post_video(client, b"x", filename="clip.avi")
    assert r1.status_code == 415
    assert r1.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"
    r2 = post_video(client, b"x", filename="clip.mp4", mime="video/x-msvideo")
    assert r2.status_code == 415
    assert r2.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"
    assert _db_counts() == before


def test_video_model_unavailable_returns_503(client) -> None:
    """Missing weights: reject before creating records, discard the saved file."""
    before = _db_counts()
    videos_dir = get_settings().storage_root / "uploads" / "videos"
    files_before = set(videos_dir.glob("*")) if videos_dir.exists() else set()

    response = post_video(client, video_bytes())
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_NOT_AVAILABLE"
    assert _db_counts() == before
    files_after = set(videos_dir.glob("*")) if videos_dir.exists() else set()
    assert files_after == files_before


def test_get_job_status_unknown_is_404(client) -> None:
    response = client.get("/api/v1/jobs/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


def test_rejects_non_positive_sampling_interval(client) -> None:
    response = post_video(client, video_bytes(), sampling_interval_seconds="0")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_interrupted_job_marked_failed_on_startup() -> None:
    """Jobs left processing by a killed app surface as failed on restart."""
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.models import Upload, utcnow
    from app.repositories import jobs as jobs_repo

    session = get_session_factory()()
    try:
        upload = Upload(
            original_filename="stuck.mp4",
            stored_filename="stuck.mp4",
            file_type="video",
            mime_type="video/mp4",
            file_path="uploads/videos/stuck.mp4",
            file_size_bytes=1,
        )
        session.add(upload)
        session.flush()
        jobs_repo.add_job(
            session,
            job_id="stuck-job",
            upload_id=upload.id,
            status="processing",
            confidence_threshold=0.25,
            model_name="best.pt",
            started_at=utcnow(),
        )
        session.commit()
    finally:
        session.close()

    with TestClient(create_app()):  # lifespan runs the interrupted-job sweep
        pass

    session = get_session_factory()()
    try:
        job = jobs_repo.get_job(session, "stuck-job")
        assert job.status == "failed"
        assert job.error_code == "JOB_PROCESSING_FAILED"
        assert "restart" in (job.error_message or "").lower()
        assert job.completed_at is not None
    finally:
        session.close()

    _cleanup_rows()
