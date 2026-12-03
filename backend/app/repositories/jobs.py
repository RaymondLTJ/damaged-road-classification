"""Repository for ``processing_jobs`` rows."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from app.models import Detection, ProcessingJob, Upload


def _start_of_day(day: date) -> datetime:
    """Midnight UTC of *day* (storage timestamps are UTC-aware)."""
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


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


def update_progress(
    session: Session,
    job: ProcessingJob,
    *,
    processed_frames: int,
    total_frames: int | None = None,
    progress_percent: int | None = None,
) -> None:
    """Persist frame progress so GET /jobs/{id} can show live status."""
    job.processed_frames = processed_frames
    if total_frames is not None:
        job.total_frames = total_frames
    if progress_percent is not None:
        job.progress_percent = max(0, min(100, progress_percent))
    session.flush()


def fail_interrupted_jobs(session: Session, *, failed_at: datetime) -> int:
    """Mark queued/processing jobs as failed on startup (docs/TEST_PLAN.md).

    The in-process worker loses in-flight work when the app stops; surfacing
    that as an explicit failure is better than leaving jobs stuck forever.
    Returns the number of jobs updated.
    """
    result = session.execute(
        update(ProcessingJob)
        .where(ProcessingJob.status.in_(("queued", "processing")))
        .values(
            status="failed",
            error_code="JOB_PROCESSING_FAILED",
            error_message="Processing was interrupted by an application restart.",
            completed_at=failed_at,
        )
    )
    session.flush()
    return result.rowcount or 0


def list_history(
    session: Session,
    *,
    file_type: str | None = None,
    status: str | None = None,
    class_label: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[ProcessingJob], int]:
    """Filtered history page: newest jobs first, plus the total match count.

    ``class_label`` keeps only jobs that have at least one detection of that
    class; ``date_from``/``date_to`` filter the upload day (inclusive, UTC).
    """
    stmt = select(ProcessingJob)
    if file_type is not None or date_from is not None or date_to is not None:
        stmt = stmt.join(Upload, Upload.id == ProcessingJob.upload_id)

    if file_type is not None:
        stmt = stmt.where(Upload.file_type == file_type)
    if status is not None:
        stmt = stmt.where(ProcessingJob.status == status)
    if date_from is not None:
        stmt = stmt.where(Upload.created_at >= _start_of_day(date_from))
    if date_to is not None:
        stmt = stmt.where(Upload.created_at < _start_of_day(date_to + timedelta(days=1)))
    if class_label is not None:
        stmt = stmt.where(
            select(Detection.id)
            .where(
                Detection.job_id == ProcessingJob.id,
                Detection.class_label == class_label,
            )
            .exists()
        )

    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = session.scalars(
        stmt.options(selectinload(ProcessingJob.upload))
        .order_by(ProcessingJob.created_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return list(rows), total
