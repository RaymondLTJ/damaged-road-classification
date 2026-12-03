"""Repository for ``processing_jobs`` rows."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ProcessingJob


def add_job(
    session: Session,
    *,
    job_id: str,
    upload_id: int,
    status: str,
    confidence_threshold: float,
    model_name: str | None,
    sampling_interval_seconds: float | None = None,
    started_at: datetime | None = None,
) -> ProcessingJob:
    job = ProcessingJob(
        id=job_id,
        upload_id=upload_id,
        status=status,
        confidence_threshold=confidence_threshold,
        model_name=model_name,
        sampling_interval_seconds=sampling_interval_seconds,
        started_at=started_at,
    )
    session.add(job)
    session.flush()
    return job


def get_job(session: Session, job_id: str) -> ProcessingJob | None:
    return session.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))


def mark_completed(
    session: Session,
    job: ProcessingJob,
    *,
    completed_at: datetime,
    annotated_path: str | None = None,
) -> None:
    job.status = "completed"
    job.progress_percent = 100
    job.completed_at = completed_at
    if annotated_path is not None:
        job.annotated_path = annotated_path
    session.flush()


def mark_failed(
    session: Session,
    job: ProcessingJob,
    *,
    error_code: str,
    error_message: str,
    failed_at: datetime,
) -> None:
    job.status = "failed"
    job.error_code = error_code
    job.error_message = error_message
    job.completed_at = failed_at
    session.flush()
