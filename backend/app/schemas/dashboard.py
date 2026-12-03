"""Pydantic response models for the dashboard endpoint."""
from __future__ import annotations

from pydantic import BaseModel

from app.schemas.history import HistoryListItem


class DashboardOut(BaseModel):
    """Aggregate counters plus the most recent runs (FR-015)."""

    uploads: int
    jobs_completed: int
    jobs_failed: int
    crack_detections: int
    pothole_detections: int
    latest_jobs: list[HistoryListItem]
