"""Aggregate counters for the dashboard (FR-015)."""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Detection, ProcessingJob, Upload


def dashboard_counts(session: Session) -> dict[str, int]:
    """Totals across all uploads, jobs, and detections.

    Returns keys: uploads, jobs_completed, jobs_failed,
    crack_detections, pothole_detections.
    """
    uploads = session.scalar(select(func.count()).select_from(Upload)) or 0

    # One grouped query per table instead of five separate counts.
    job_counts = dict(
        session.execute(
            select(ProcessingJob.status, func.count()).group_by(ProcessingJob.status)
        ).all()
    )
    class_counts = dict(
        session.execute(
            select(Detection.class_label, func.count()).group_by(Detection.class_label)
        ).all()
    )

    return {
        "uploads": uploads,
        "jobs_completed": job_counts.get("completed", 0),
        "jobs_failed": job_counts.get("failed", 0),
        "crack_detections": class_counts.get("crack", 0),
        "pothole_detections": class_counts.get("pothole", 0),
    }
