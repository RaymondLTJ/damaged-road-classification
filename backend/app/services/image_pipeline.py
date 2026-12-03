"""Image upload use case: validate -> store -> infer -> persist.

Kept out of the route layer so HTTP concerns stay in routes/
(docs/ARCHITECTURE.md section 5). Validation order is deliberate:

1. extension + MIME + decodability  (reject bad input before touching disk)
2. size limit while streaming       (partial files are deleted on failure)
3. model availability               (reject before creating any records;
                                      the just-saved file is removed again)
4. inference                        (failures mark the job failed, never fake success)
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError, ErrorCodes
from app.models import Detection, utcnow
from app.repositories import detections as detections_repo
from app.repositories import jobs as jobs_repo
from app.repositories import uploads as uploads_repo
from app.services import inference, storage

logger = logging.getLogger("roadwatch.images")

ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png"})


def _assert_decodable(file: UploadFile) -> None:
    """Fail with INVALID_MEDIA_FILE when the bytes are not a readable image."""
    from PIL import Image, UnidentifiedImageError

    try:
        file.file.seek(0)
        with Image.open(file.file) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        raise AppError(
            ErrorCodes.INVALID_MEDIA_FILE,
            "The file could not be read as an image. It may be corrupt.",
            400,
        ) from None
    finally:
        file.file.seek(0)  # rewind so save_upload can stream it


def process_image_upload(
    file: UploadFile,
    *,
    session: Session,
    settings: Settings,
    road_name: str | None = None,
    city: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    notes: str | None = None,
) -> dict:
    """Run the full image flow and return the API response payload."""
    # 1. extension + MIME
    original_filename = storage.sanitize_display_filename(file.filename or "")
    suffix = Path(original_filename).suffix.lower()
    if suffix not in settings.allowed_image_extensions:
        raise AppError(
            ErrorCodes.UNSUPPORTED_MEDIA_TYPE,
            "Please upload a JPG, JPEG, or PNG image.",
            415,
            {"allowed_extensions": sorted(settings.allowed_image_extensions)},
        )
    declared_mime = (file.content_type or "").split(";")[0].strip().lower()
    if declared_mime not in ALLOWED_IMAGE_MIME_TYPES:
        raise AppError(
            ErrorCodes.UNSUPPORTED_MEDIA_TYPE,
            "Please upload a JPG, JPEG, or PNG image.",
            415,
            {"allowed_content_types": sorted(ALLOWED_IMAGE_MIME_TYPES)},
        )

    # 2. decodability (before anything is written)
    _assert_decodable(file)

    # 3. store the file (streams, enforces the size limit, unique name)
    relative_path, stored_filename, size_bytes = storage.save_upload(
        file,
        subfolder="uploads/images",
        allowed_extensions=settings.allowed_image_extensions,
        max_bytes=settings.max_image_size_bytes,
        settings=settings,
    )

    # 4. model availability (before any records are created — the just-saved
    #    file is removed again so a rejected request leaves nothing behind)
    if not settings.model_available:
        saved_file = settings.storage_root / relative_path
        try:
            saved_file.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove %s after MODEL_NOT_AVAILABLE", saved_file)
        raise AppError(
            ErrorCodes.MODEL_NOT_AVAILABLE,
            "The detection model is not available. Place the weights file at "
            f"{settings.model_path.name} (see MODEL_PATH).",
            503,
        )

    # 5. persist upload + job (job starts in "processing"; this flow is synchronous)
    upload = uploads_repo.add_upload(
        session,
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_type="image",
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
        status="processing",
        confidence_threshold=settings.confidence_threshold,
        model_name=settings.model_path.name,
        started_at=utcnow(),
    )

    # 6. inference -> annotated image next to the other results
    annotated_name = f"{Path(stored_filename).stem}_annotated{suffix}"
    annotated_relative = f"results/annotated_images/{annotated_name}"
    annotated_path = settings.storage_root / annotated_relative

    try:
        predictions = inference.run_inference(
            settings.storage_root / relative_path,
            annotated_dest=annotated_path,
            settings=settings,
        )
    except AppError as exc:
        # e.g. model failed to load — record the failure honestly
        jobs_repo.mark_failed(
            session, job, error_code=exc.code, error_message=exc.message, failed_at=utcnow()
        )
        session.commit()
        raise
    except Exception:
        logger.exception("Inference failed for job %s", job.id)
        jobs_repo.mark_failed(
            session,
            job,
            error_code=ErrorCodes.JOB_PROCESSING_FAILED,
            error_message="Detection failed while processing the image. Check the backend logs.",
            failed_at=utcnow(),
        )
        session.commit()
        raise AppError(
            ErrorCodes.JOB_PROCESSING_FAILED,
            "Detection failed while processing the image. Check the backend logs.",
            500,
        ) from None

    # 7. persist detections + finish the job
    detection_rows = detections_repo.add_detections(session, job.id, predictions)
    jobs_repo.mark_completed(
        session, job, completed_at=utcnow(), annotated_path=annotated_relative
    )
    session.commit()

    # 8. build the response (docs/API_CONTRACT.md section 2)
    counts = {"crack": 0, "pothole": 0}
    for prediction in predictions:
        counts[prediction["class_label"]] = counts.get(prediction["class_label"], 0) + 1

    return {
        "upload_id": upload.id,
        "job_id": job.id,
        "status": job.status,
        "summary": {
            "total_detections": len(predictions),
            "crack": counts["crack"],
            "pothole": counts["pothole"],
        },
        "original_media_url": storage.media_url(relative_path),
        "annotated_media_url": storage.media_url(annotated_relative),
        "detections": [
            {
                "id": row.id,
                "class_label": row.class_label,
                "confidence_score": row.confidence_score,
                "bbox": {
                    "x1": row.bbox_x1,
                    "y1": row.bbox_y1,
                    "x2": row.bbox_x2,
                    "y2": row.bbox_y2,
                },
                "frame_index": row.frame_index,
                "timestamp_seconds": row.timestamp_seconds,
            }
            for row in detection_rows
        ],
    }
