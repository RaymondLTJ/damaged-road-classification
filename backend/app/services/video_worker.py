"""Bounded in-process video job worker (docs/ARCHITECTURE.md section 6).

A single daemon thread processes one job at a time (the MVP default
MAX_CONCURRENT_VIDEO_JOBS=1), so long videos never block the API —
health/status endpoints stay responsive while a job runs (NFR-003).

Trade-off (documented): queued/in-flight work is lost if the app stops.
On startup, ``repositories.jobs.fail_interrupted_jobs`` marks those jobs
failed so the UI can explain what happened instead of showing them stuck.
"""
from __future__ import annotations

import logging
import math
import queue
import threading

import cv2

from app.core.config import Settings
from app.core.errors import AppError, ErrorCodes
from app.db import get_session_factory
from app.models import ProcessingJob, utcnow
from app.repositories import detections as detections_repo
from app.repositories import jobs as jobs_repo
from app.services import inference

logger = logging.getLogger("roadwatch.video")

_jobs: queue.Queue[tuple[str, Settings]] = queue.Queue()
_thread: threading.Thread | None = None
_thread_lock = threading.Lock()


def submit(job_id: str, settings: Settings) -> None:
    """Queue a job for background processing, starting the worker if needed.

    ``settings`` travels with the job so background processing uses the
    same configuration (and test overrides) as the submitting request.
    """
    global _thread
    with _thread_lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(
                target=_worker_loop, name="video-worker", daemon=True
            )
            _thread.start()
    _jobs.put((job_id, settings))


def _worker_loop() -> None:
    while True:
        job_id, settings = _jobs.get()
        try:
            _process_job(job_id, settings)
        except Exception:  # noqa: BLE001 - the worker must never die
            logger.exception("Unhandled error while processing job %s", job_id)
        finally:
            _jobs.task_done()


def _process_job(job_id: str, settings: Settings) -> None:
    session = get_session_factory()()
    try:
        job = jobs_repo.get_job(session, job_id)
        if job is None or job.status != "queued":
            return  # already handled elsewhere (e.g. interrupted at startup)
        job.status = "processing"
        job.started_at = utcnow()
        session.commit()

        try:
            _run_video(job, settings, session)
        except AppError as exc:
            logger.warning("Job %s failed: %s (%s)", job_id, exc.message, exc.code)
            jobs_repo.mark_failed(
                session,
                job,
                error_code=exc.code,
                error_message=exc.message,
                failed_at=utcnow(),
            )
            session.commit()
            return
        except Exception:
            logger.exception("Job %s crashed", job_id)
            jobs_repo.mark_failed(
                session,
                job,
                error_code=ErrorCodes.JOB_PROCESSING_FAILED,
                error_message="Video processing failed. Check the backend logs.",
                failed_at=utcnow(),
            )
            session.commit()
            return

        jobs_repo.mark_completed(session, job, completed_at=utcnow())
        session.commit()
    finally:
        session.close()


def _run_video(job: ProcessingJob, settings: Settings, session) -> None:
    """Read the video sequentially and run detection on sampled frames.

    Frame sampling: every ``round(fps * interval)`` frames (the default
    1.0 s interval at 8 fps samples every 8th frame). Progress and
    detections are committed after every sampled frame so
    GET /jobs/{id} shows live status.
    """
    video_path = settings.storage_root / job.upload.file_path
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise AppError(
                ErrorCodes.INVALID_MEDIA_FILE,
                "The video could not be opened. It may be corrupt.",
                400,
            )
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            raise AppError(
                ErrorCodes.INVALID_MEDIA_FILE,
                "The video has no readable frame rate. It may be corrupt.",
                400,
            )

        interval = (
            job.sampling_interval_seconds or settings.video_sampling_interval_seconds
        )
        step = max(1, round(fps * interval))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total: int | None = max(1, math.ceil(frame_count / step)) if frame_count > 0 else None
        jobs_repo.update_progress(
            session, job, processed_frames=0, total_frames=total, progress_percent=0
        )
        session.commit()

        processed = 0
        frame_index = -1
        while True:
            if not capture.grab():
                break
            frame_index += 1
            if frame_index % step != 0:
                continue
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                raise AppError(
                    ErrorCodes.INVALID_MEDIA_FILE,
                    "The video could not be decoded. It may be corrupt.",
                    400,
                )

            processed += 1
            snapshot = _process_frame(job, settings, session, frame, frame_index, fps)

            percent = min(99, round(processed * 100 / total)) if total else None
            jobs_repo.update_progress(
                session,
                job,
                processed_frames=processed,
                total_frames=total,
                progress_percent=percent,
            )
            session.commit()

        if processed == 0:
            raise AppError(
                ErrorCodes.INVALID_MEDIA_FILE,
                "No frames could be read from this video.",
                400,
            )
        # Store the actual counts (estimates from metadata can differ).
        job.total_frames = processed
        session.flush()
    finally:
        capture.release()


def _process_frame(
    job: ProcessingJob,
    settings: Settings,
    session,
    frame,
    frame_index: int,
    fps: float,
) -> str | None:
    """Run inference on one sampled frame; persist detections.

    Returns the relative snapshot path when the frame has at least one
    detection, else None (the annotated file is removed again to keep
    storage lean — only evidence frames are kept).
    """
    # Bound processing resolution (VIDEO_MAX_SIDE, default 1280 px).
    # Boxes are stored in this processed frame's space, matching the snapshot.
    height, width = frame.shape[:2]
    long_side = max(height, width)
    if long_side > settings.video_max_side:
        scale = settings.video_max_side / long_side
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)))

    # Record the processed frame size that bbox coordinates refer to. The UI
    # uses it to scale boxes onto the original video for the playback overlay.
    if job.frame_width is None:
        job.frame_height, job.frame_width = frame.shape[:2]

    snapshot_relative = f"results/annotated_frames/{job.id[:8]}_f{frame_index}.jpg"
    snapshot_path = settings.storage_root / snapshot_relative
    predictions = inference.run_inference(
        frame, annotated_dest=snapshot_path, settings=settings
    )
    if predictions:
        snapshot: str | None = snapshot_relative
    else:
        snapshot_path.unlink(missing_ok=True)
        snapshot = None

    detections_repo.add_detections(
        session,
        job.id,
        predictions,
        frame_index=frame_index,
        timestamp_seconds=frame_index / fps,
        snapshot_path=snapshot,
    )
    return snapshot
