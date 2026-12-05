"""Schemas for history endpoints (docs/API_CONTRACT.md section 4).

Never exposes absolute filesystem paths — only safe media URLs and metadata.
"""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from app.schemas import JobError
from app.schemas.uploads import DetectionOut, DetectionSummary


class HistoryUploadInfo(BaseModel):
    upload_id: int
    original_filename: str
    file_type: str  # "image" | "video"
    file_size_bytes: int
    road_name: str | None = None
    city: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    notes: str | None = None
    created_at: datetime


class HistoryDetailOut(BaseModel):
    """GET /api/v1/history/{job_id} response."""

    job_id: str
    status: str
    progress_percent: int
    confidence_threshold: float
    model_name: str | None = None
    sampling_interval_seconds: float | None = None  # video only
    # Video only: pixel size of the processed frame that bbox coordinates refer
    # to (frames larger than VIDEO_MAX_SIDE are resized before inference).
    # Null for image jobs and for video jobs processed before this was recorded.
    frame_width: int | None = None
    frame_height: int | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: JobError | None = None
    summary: DetectionSummary
    upload: HistoryUploadInfo
    original_media_url: str
    annotated_media_url: str | None = None  # null for video/failed jobs
    detections: list[DetectionOut]


class HistoryListItem(BaseModel):
    """One row of the history list."""

    job_id: str
    status: str
    created_at: datetime
    error: JobError | None = None
    summary: DetectionSummary
    upload: HistoryUploadInfo


class HistoryListOut(BaseModel):
    """GET /api/v1/history list response (contract section 4)."""

    items: list[HistoryListItem]
    total: int
    limit: int
    offset: int
