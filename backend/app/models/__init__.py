"""SQLAlchemy ORM models (docs/DATA_MODEL.md).

Storage layout reminder: only relative paths and metadata live in SQLite;
media bytes stay on disk under the configured storage root.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from app.db import Base


def utcnow() -> datetime:
    """Current time in UTC (stored as an aware datetime)."""
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """A ``DateTime`` that is always UTC, and always tz-aware on the way out.

    SQLite has no timezone type: a value written as aware UTC comes back naive,
    and the API then serializes it without an offset. The browser reads an
    offset-less timestamp as *local* time, which shifts every "Uploaded" label
    by the UTC offset. Storing naive UTC wall time and re-attaching UTC on read
    keeps the file plain and the API honest (the contract shows a `Z` suffix).
    """

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value  # documented as UTC; callers always pass utcnow()
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class Upload(Base):
    """One uploaded image or video file."""

    __tablename__ = "uploads"

    id: Mapped[int] = mapped_column(primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    file_type: Mapped[str] = mapped_column(String(16))  # "image" | "video"
    mime_type: Mapped[str] = mapped_column(String(127))
    file_path: Mapped[str] = mapped_column(String(512))  # relative to storage root
    file_size_bytes: Mapped[int] = mapped_column(Integer)

    # Optional location metadata (camera/scene reference only, per PRD section 9)
    road_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    city: Mapped[str | None] = mapped_column(String(255), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    jobs: Mapped[list["ProcessingJob"]] = relationship(back_populates="upload")

    __table_args__ = (
        Index("ix_uploads_created_at", "created_at"),
        Index("ix_uploads_file_type", "file_type"),
        CheckConstraint("file_type IN ('image', 'video')", name="ck_uploads_file_type"),
        CheckConstraint("file_size_bytes > 0", name="ck_uploads_file_size"),
    )


class ProcessingJob(Base):
    """A unit of processing for one upload (image or video)."""

    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # UUID
    upload_id: Mapped[int] = mapped_column(ForeignKey("uploads.id"))
    status: Mapped[str] = mapped_column(String(16))  # queued/processing/completed/failed/cancelled
    progress_percent: Mapped[int] = mapped_column(Integer, default=0)
    total_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)  # video only
    processed_frames: Mapped[int] = mapped_column(Integer, default=0)
    sampling_interval_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Video only: pixel size of the processed frame that bbox coordinates refer
    # to. Frames larger than VIDEO_MAX_SIDE are resized before inference, so the
    # UI needs these to scale boxes onto the original video during playback.
    frame_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence_threshold: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str | None] = mapped_column(String(127), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Image jobs: relative path to the annotated result under the storage root.
    # Video jobs leave this null — their per-frame results live in detections.snapshot_path.
    annotated_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    upload: Mapped[Upload] = relationship(back_populates="jobs")
    detections: Mapped[list["Detection"]] = relationship(back_populates="job")

    __table_args__ = (
        Index("ix_processing_jobs_status", "status"),
        Index("ix_processing_jobs_created_at", "created_at"),
        Index("ix_processing_jobs_upload_id", "upload_id"),
        CheckConstraint(
            "status IN ('queued', 'processing', 'completed', 'failed', 'cancelled')",
            name="ck_processing_jobs_status",
        ),
        CheckConstraint(
            "progress_percent >= 0 AND progress_percent <= 100",
            name="ck_processing_jobs_progress",
        ),
        CheckConstraint(
            "confidence_threshold >= 0 AND confidence_threshold <= 1",
            name="ck_processing_jobs_confidence",
        ),
    )


class Detection(Base):
    """One predicted bounding box on a frame (or on a still image)."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("processing_jobs.id"))
    class_label: Mapped[str] = mapped_column(String(32))  # "crack" | "pothole"
    confidence_score: Mapped[float] = mapped_column(Float)

    # Pixel coordinates in the source image/frame coordinate space
    bbox_x1: Mapped[float] = mapped_column(Float)
    bbox_y1: Mapped[float] = mapped_column(Float)
    bbox_x2: Mapped[float] = mapped_column(Float)
    bbox_y2: Mapped[float] = mapped_column(Float)

    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)  # null for images
    timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    snapshot_path: Mapped[str | None] = mapped_column(String(512), nullable=True)  # relative

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    job: Mapped[ProcessingJob] = relationship(back_populates="detections")

    __table_args__ = (
        Index("ix_detections_job_id", "job_id"),
        Index("ix_detections_class_label", "class_label"),
        Index("ix_detections_timestamp_seconds", "timestamp_seconds"),
        CheckConstraint(
            "class_label IN ('crack', 'pothole')", name="ck_detections_class_label"
        ),
        CheckConstraint(
            "confidence_score >= 0 AND confidence_score <= 1",
            name="ck_detections_confidence",
        ),
        CheckConstraint("bbox_x2 > bbox_x1 AND bbox_y2 > bbox_y1", name="ck_detections_bbox"),
    )
