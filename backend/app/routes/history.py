"""History endpoints — request parsing and response mapping only."""
from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.errors import AppError, ErrorCodes
from app.db import get_db
from app.repositories import detections as detections_repo
from app.repositories import jobs as jobs_repo
from app.repositories import uploads as uploads_repo
from app.schemas.history import (
    HistoryDetailOut,
    HistoryListItem,
    HistoryListOut,
    HistoryUploadInfo,
    JobError,
)
from app.schemas.uploads import DetectionOut, DetectionSummary
from app.services import storage

router = APIRouter(prefix="/api/v1", tags=["history"])


def _upload_info(upload) -> HistoryUploadInfo:
    return HistoryUploadInfo(
        upload_id=upload.id,
        original_filename=upload.original_filename,
        file_type=upload.file_type,
        file_size_bytes=upload.file_size_bytes,
        road_name=upload.road_name,
        city=upload.city,
        latitude=upload.latitude,
        longitude=upload.longitude,
        notes=upload.notes,
        created_at=upload.created_at,
    )


def build_history_item(job, summary: dict) -> HistoryListItem:
    """Map one job row (with ``upload`` loaded) to a list item.

    Shared by the history list and the dashboard's latest-jobs section.
    """
    return HistoryListItem(
        job_id=job.id,
        status=job.status,
        created_at=job.created_at,
        error=JobError(code=job.error_code, message=job.error_message)
        if job.error_code
        else None,
        summary=DetectionSummary(**summary),
        upload=_upload_info(job.upload),
    )


_EMPTY_SUMMARY = {"total_detections": 0, "crack": 0, "pothole": 0}


@router.get("/history", response_model=HistoryListOut)
def list_history(
    file_type: Literal["image", "video"] | None = Query(None),
    status: Literal["queued", "processing", "completed", "failed", "cancelled"]
    | None = Query(None),
    class_label: Literal["crack", "pothole"] | None = Query(None),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_db),
) -> HistoryListOut:
    """Paginated, filterable history list (contract section 4)."""
    jobs, total = jobs_repo.list_history(
        session,
        file_type=file_type,
        status=status,
        class_label=class_label,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )
    summaries = detections_repo.summarize_jobs(session, [job.id for job in jobs])

    items = [
        build_history_item(job, summaries.get(job.id, _EMPTY_SUMMARY))
        for job in jobs
    ]
    return HistoryListOut(items=items, total=total, limit=limit, offset=offset)


@router.get("/history/{job_id}", response_model=HistoryDetailOut)
def get_history_detail(job_id: str, session: Session = Depends(get_db)) -> HistoryDetailOut:
    """Full detail for one job: upload metadata, status, detections, media URLs.

    Only safe media URLs are returned — never absolute filesystem paths.
    """
    job = jobs_repo.get_job(session, job_id)
    if job is None:
        raise AppError(
            ErrorCodes.JOB_NOT_FOUND, "No job found with that ID.", 404
        )
    upload = uploads_repo.get_upload(session, job.upload_id)
    rows = detections_repo.list_for_job(session, job_id)

    counts = {"crack": 0, "pothole": 0}
    for row in rows:
        counts[row.class_label] = counts.get(row.class_label, 0) + 1

    return HistoryDetailOut(
        job_id=job.id,
        status=job.status,
        progress_percent=job.progress_percent,
        confidence_threshold=job.confidence_threshold,
        model_name=job.model_name,
        sampling_interval_seconds=job.sampling_interval_seconds,
        frame_width=job.frame_width,
        frame_height=job.frame_height,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error=JobError(code=job.error_code, message=job.error_message)
        if job.error_code
        else None,
        summary=DetectionSummary(
            total_detections=len(rows),
            crack=counts["crack"],
            pothole=counts["pothole"],
        ),
        upload=_upload_info(upload),
        original_media_url=storage.media_url(upload.file_path),
        annotated_media_url=storage.media_url(job.annotated_path)
        if job.annotated_path
        else None,
        detections=[
            DetectionOut(
                id=row.id,
                class_label=row.class_label,
                confidence_score=row.confidence_score,
                bbox={
                    "x1": row.bbox_x1,
                    "y1": row.bbox_y1,
                    "x2": row.bbox_x2,
                    "y2": row.bbox_y2,
                },
                frame_index=row.frame_index,
                timestamp_seconds=row.timestamp_seconds,
                snapshot_path=row.snapshot_path,
            )
            for row in rows
        ],
    )
