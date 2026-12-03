"""Repository for ``detections`` rows."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Detection, ProcessingJob, Upload


def _start_of_day(day: date) -> datetime:
    """Midnight UTC of *day* (storage timestamps are UTC-aware)."""
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


def add_detections(
    session: Session,
    job_id: str,
    predictions: list[dict],
    *,
    frame_index: int | None = None,
    timestamp_seconds: float | None = None,
    snapshot_path: str | None = None,
) -> list[Detection]:
    """Insert one row per prediction and return the persisted models.

    Each prediction dict comes from ``services.inference.run_inference``.
    Still images leave ``frame_index``/``timestamp_seconds``/``snapshot_path``
    null; video calls pass them per sampled frame.
    """
    rows = [
        Detection(
            job_id=job_id,
            class_label=prediction["class_label"],
            confidence_score=prediction["confidence_score"],
            bbox_x1=prediction["bbox"]["x1"],
            bbox_y1=prediction["bbox"]["y1"],
            bbox_x2=prediction["bbox"]["x2"],
            bbox_y2=prediction["bbox"]["y2"],
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            snapshot_path=snapshot_path,
        )
        for prediction in predictions
    ]
    session.add_all(rows)
    session.flush()
    return rows


def list_for_job(session: Session, job_id: str) -> list[Detection]:
    """All detections for a job in insertion order (frame order for video)."""
    return list(
        session.scalars(
            select(Detection)
            .where(Detection.job_id == job_id)
            .order_by(Detection.id)
        ).all()
    )


def summarize_jobs(session: Session, job_ids: list[str]) -> dict[str, dict[str, int]]:
    """Detection counts per job in one query: {job_id: {total, crack, pothole}}."""
    if not job_ids:
        return {}
    rows = session.execute(
        select(Detection.job_id, Detection.class_label, func.count(Detection.id))
        .where(Detection.job_id.in_(job_ids))
        .group_by(Detection.job_id, Detection.class_label)
    ).all()
    summary: dict[str, dict[str, int]] = {
        job_id: {"total_detections": 0, "crack": 0, "pothole": 0} for job_id in job_ids
    }
    for job_id, class_label, count in rows:
        entry = summary.setdefault(
            job_id, {"total_detections": 0, "crack": 0, "pothole": 0}
        )
        entry["total_detections"] += count
        if class_label in ("crack", "pothole"):
            entry[class_label] += count
    return summary


def list_export_rows(
    session: Session,
    *,
    job_id: str | None = None,
    class_label: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> list[tuple[Detection, Upload, ProcessingJob]]:
    """Joined rows for CSV export, newest upload first (contract section 5)."""
    stmt = (
        select(Detection, Upload, ProcessingJob)
        .join(ProcessingJob, ProcessingJob.id == Detection.job_id)
        .join(Upload, Upload.id == ProcessingJob.upload_id)
        .order_by(Upload.created_at.desc(), Detection.id)
    )
    if job_id is not None:
        stmt = stmt.where(Detection.job_id == job_id)
    if class_label is not None:
        stmt = stmt.where(Detection.class_label == class_label)
    if date_from is not None:
        stmt = stmt.where(Upload.created_at >= _start_of_day(date_from))
    if date_to is not None:
        stmt = stmt.where(Upload.created_at < _start_of_day(date_to + timedelta(days=1)))
    return list(session.execute(stmt).all())
