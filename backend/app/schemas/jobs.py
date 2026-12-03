"""Schemas for job status polling (docs/API_CONTRACT.md section 3)."""
from __future__ import annotations

from pydantic import BaseModel

from app.schemas import JobError
from app.schemas.uploads import DetectionSummary


class JobStatusOut(BaseModel):
    """GET /api/v1/jobs/{job_id} response."""

    job_id: str
    status: str
    progress_percent: int
    total_frames: int | None = None  # video only; null until known
    processed_frames: int
    summary: DetectionSummary
    error: JobError | None = None
