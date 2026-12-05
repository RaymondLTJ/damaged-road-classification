"""Video upload use case: validate -> store -> enqueue (async processing).

Unlike the image flow, nothing here runs inference — the job is queued and
the API returns 202 immediately; ``services.video_worker`` picks it up.
Validation order mirrors the image flow: client input errors (extension,
MIME, size, duration) precede server dependency errors (model missing).
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError, ErrorCodes
from app.repositories import jobs as jobs_repo
from app.repositories import uploads as uploads_repo
from app.services import storage, video_probe, video_worker

logger = logging.getLogger("roadwatch.video")

ALLOWED_VIDEO_MIME_TYPES = frozenset({"video/mp4", "video/webm"})


def process_video_upload(
    file: UploadFile,
    *,
    session: Session,
    settings: Settings,
    sampling_interval_seconds: float | None = None,
    confidence_threshold: float | None = None,
    road_name: str | None = None,
    city: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    notes: str | None = None,
) -> dict:
    """Validate an uploaded MP4/WebM and queue it for background processing."""
    # 1. extension + MIME
    original_filename = storage.sanitize_display_filename(file.filename or "")
    suffix = Path(original_filename).suffix.lower()
    if suffix not in settings.allowed_video_extensions:
        raise AppError(
            ErrorCodes.UNSUPPORTED_MEDIA_TYPE,
            "Please upload an MP4 or WebM video.",
            415,
            {"allowed_extensions": sorted(settings.allowed_video_extensions)},
        )
    declared_mime = (file.content_type or "").split(";")[0].strip().lower()
    if declared_mime not in ALLOWED_VIDEO_MIME_TYPES:
        raise AppError(
            ErrorCodes.UNSUPPORTED_MEDIA_TYPE,
            "Please upload an MP4 or WebM video.",
            415,
            {"allowed_content_types": sorted(ALLOWED_VIDEO_MIME_TYPES)},
        )

    # 2. store the file (streams, enforces the size limit, unique name)
    relative_path, stored_filename, size_bytes = storage.save_upload(
        file,
        subfolder="uploads/videos",
        allowed_extensions=settings.allowed_video_extensions,
        max_bytes=settings.max_video_size_bytes,
        settings=settings,
    )
    saved_file = settings.storage_root / relative_path

    def discard_saved_file() -> None:
        try:
            saved_file.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove rejected upload %s", saved_file)

    # 3. duration limit. Unreadable metadata is accepted here on purpose:
    #    corrupt videos must surface as a failed job (REQUIREMENTS.md §5).
    info = video_probe.probe_video(saved_file)
    if info is not None and info.duration_seconds > settings.max_video_duration_seconds:
        discard_saved_file()
        raise AppError(
            ErrorCodes.INVALID_PARAMETER,
            f"The video is longer than the "
            f"{settings.max_video_duration_seconds}-second limit.",
            400,
            {"max_duration_seconds": settings.max_video_duration_seconds},
        )

    # 4. model availability (before any records are created)
    if not settings.model_available:
        discard_saved_file()
        raise AppError(
            ErrorCodes.MODEL_NOT_AVAILABLE,
            "The detection model is not available. Place the weights file at "
            f"{settings.model_path.name} (see MODEL_PATH).",
            503,
        )

    # 5. persist upload + queued job
    interval = (
        sampling_interval_seconds
        if sampling_interval_seconds is not None
        else settings.video_sampling_interval_seconds
    )
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.confidence_threshold
    )
    upload = uploads_repo.add_upload(
        session,
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_type="video",
        mime_type=declared_mime,
        file_path=relative_path,
        file_size_bytes=size_bytes,
        road_name=road_name,
        city=city,
        latitude=latitude,
        longitude=longitude,
        notes=notes,
    )
    job = jobs_repo.add_job(
        session,
        job_id=str(uuid.uuid4()),
        upload_id=upload.id,
        status="queued",
        confidence_threshold=threshold,
        model_name=settings.model_path.name,
        sampling_interval_seconds=interval,
    )
    session.commit()

    # 6. hand off to the background worker; the API returns immediately
    video_worker.submit(job.id, settings)

    return {"upload_id": upload.id, "job_id": job.id, "status": job.status}
