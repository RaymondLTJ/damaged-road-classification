"""Repository for ``detections`` rows."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Detection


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
