"""Job status endpoints — request parsing and response mapping only."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.errors import AppError, ErrorCodes
from app.db import get_db
from app.repositories import detections as detections_repo
from app.repositories import jobs as jobs_repo
from app.schemas import JobError
from app.schemas.jobs import JobStatusOut
from app.schemas.uploads import DetectionSummary

router = APIRouter(prefix="/api/v1", tags=["jobs"])


@router.get("/jobs/{job_id}", response_model=JobStatusOut)
def get_job_status(job_id: str, session: Session = Depends(get_db)) -> JobStatusOut:
    """Poll one job's status, progress, and detection summary (contract §3)."""
    job = jobs_repo.get_job(session, job_id)
    if job is None:
        raise AppError(ErrorCodes.JOB_NOT_FOUND, "No job found with that ID.", 404)
    rows = detections_repo.list_for_job(session, job_id)

    counts = {"crack": 0, "pothole": 0}
    for row in rows:
        counts[row.class_label] = counts.get(row.class_label, 0) + 1

    return JobStatusOut(
        job_id=job.id,
        status=job.status,
        progress_percent=job.progress_percent,
        total_frames=job.total_frames,
        processed_frames=job.processed_frames,
        summary=DetectionSummary(
            total_detections=len(rows),
            crack=counts["crack"],
            pothole=counts["pothole"],
        ),
        error=JobError(code=job.error_code, message=job.error_message)
        if job.error_code
        else None,
    )
