"""Database persistence test (Phase 1 exit criteria)."""
from __future__ import annotations

import uuid

from sqlalchemy import delete, select

from app.db import get_session_factory
from app.models import Detection, ProcessingJob, Upload


def test_upload_job_detection_roundtrip() -> None:
    session = get_session_factory()()
    try:
        upload = Upload(
            original_filename="road.jpg",
            stored_filename="abc123.jpg",
            file_type="image",
            mime_type="image/jpeg",
            file_path="uploads/images/abc123.jpg",
            file_size_bytes=1024,
        )
        session.add(upload)
        session.flush()

        job = ProcessingJob(
            id=str(uuid.uuid4()),
            upload_id=upload.id,
            status="completed",
            confidence_threshold=0.25,
            model_name="best.pt",
        )
        session.add(job)
        session.flush()

        session.add(
            Detection(
                job_id=job.id,
                class_label="pothole",
                confidence_score=0.91,
                bbox_x1=80,
                bbox_y1=120,
                bbox_x2=240,
                bbox_y2=300,
            )
        )
        session.commit()

        stored_upload = session.scalar(select(Upload).where(Upload.id == upload.id))
        assert stored_upload is not None
        assert stored_upload.file_path == "uploads/images/abc123.jpg"

        stored_job = session.scalar(select(ProcessingJob).where(ProcessingJob.id == job.id))
        assert stored_job is not None
        assert stored_job.status == "completed"
        assert stored_job.upload_id == upload.id

        stored_detection = session.scalar(
            select(Detection).where(Detection.job_id == job.id)
        )
        assert stored_detection is not None
        assert stored_detection.class_label == "pothole"
        assert stored_detection.confidence_score == 0.91
        assert stored_detection.bbox_x2 > stored_detection.bbox_x1

        # Cleanup so the shared test database stays deterministic.
        session.execute(delete(Detection).where(Detection.job_id == job.id))
        session.execute(delete(ProcessingJob).where(ProcessingJob.id == job.id))
        session.execute(delete(Upload).where(Upload.id == upload.id))
        session.commit()
    finally:
        session.close()


def test_bbox_constraint_rejects_inverted_box() -> None:
    """DB-level CHECK must reject x2 <= x1 (docs/DATA_MODEL.md section 5)."""
    import pytest
    from sqlalchemy.exc import IntegrityError

    session = get_session_factory()()
    try:
        upload = Upload(
            original_filename="bad.jpg",
            stored_filename="bad.jpg",
            file_type="image",
            mime_type="image/jpeg",
            file_path="uploads/images/bad.jpg",
            file_size_bytes=10,
        )
        session.add(upload)
        session.flush()
        job = ProcessingJob(
            id=str(uuid.uuid4()),
            upload_id=upload.id,
            status="completed",
            confidence_threshold=0.25,
        )
        session.add(job)
        session.flush()
        session.add(
            Detection(
                job_id=job.id,
                class_label="crack",
                confidence_score=0.5,
                bbox_x1=100,
                bbox_y1=100,
                bbox_x2=50,
                bbox_y2=200,
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()
        session.execute(delete(ProcessingJob).where(ProcessingJob.id == job.id))
        session.execute(delete(Upload).where(Upload.id == upload.id))
        session.commit()
    finally:
        session.close()
