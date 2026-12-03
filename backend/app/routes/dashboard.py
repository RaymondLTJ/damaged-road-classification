"""Dashboard endpoint — aggregate counters and latest runs (FR-015)."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.repositories import dashboard as dashboard_repo
from app.repositories import detections as detections_repo
from app.repositories import jobs as jobs_repo
from app.routes.history import _EMPTY_SUMMARY, build_history_item
from app.schemas.dashboard import DashboardOut

router = APIRouter(prefix="/api/v1", tags=["dashboard"])

LATEST_JOBS = 5


@router.get("/dashboard", response_model=DashboardOut)
def get_dashboard(session: Session = Depends(get_db)) -> DashboardOut:
    """Totals for uploads, job outcomes, and per-class detections,
    plus the five most recent runs for the dashboard table."""
    counts = dashboard_repo.dashboard_counts(session)
    jobs, _ = jobs_repo.list_history(session, limit=LATEST_JOBS)
    summaries = detections_repo.summarize_jobs(session, [job.id for job in jobs])
    latest = [
        build_history_item(job, summaries.get(job.id, _EMPTY_SUMMARY))
        for job in jobs
    ]
    return DashboardOut(**counts, latest_jobs=latest)
