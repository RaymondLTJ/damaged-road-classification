"""Report/export endpoints (docs/API_CONTRACT.md section 5)."""
from __future__ import annotations

import csv
import io
from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.db import get_db
from app.repositories import detections as detections_repo

router = APIRouter(prefix="/api/v1", tags=["reports"])

# Agreed detection fields (docs/REQUIREMENTS.md section 4) — no absolute paths.
CSV_COLUMNS = [
    "job_id",
    "uploaded_at",
    "original_filename",
    "file_type",
    "job_status",
    "road_name",
    "city",
    "class_label",
    "confidence_score",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "frame_index",
    "timestamp_seconds",
]

# Spreadsheet software evaluates a cell starting with one of these characters as
# a formula (CSV injection). Road names, cities and filenames are user-supplied,
# so an export opened in Excel must not execute them.
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _csv_safe(value: object) -> object:
    """Disarm one CSV cell; numbers and ordinary text pass through unchanged."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


@router.get("/reports/detections.csv")
def export_detections_csv(
    job_id: str | None = Query(None),
    class_label: Literal["crack", "pothole"] | None = Query(None),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    session: Session = Depends(get_db),
) -> Response:
    """Download detection rows as CSV (attachment). Empty result = header only."""
    rows = detections_repo.list_export_rows(
        session,
        job_id=job_id,
        class_label=class_label,
        date_from=date_from,
        date_to=date_to,
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    for detection, upload, job in rows:
        row = [
            job.id,
            upload.created_at.isoformat(),
            upload.original_filename,
            upload.file_type,
            job.status,
            upload.road_name or "",
            upload.city or "",
            detection.class_label,
            detection.confidence_score,
            round(detection.bbox_x1, 2),
            round(detection.bbox_y1, 2),
            round(detection.bbox_x2, 2),
            round(detection.bbox_y2, 2),
            detection.frame_index if detection.frame_index is not None else "",
            detection.timestamp_seconds if detection.timestamp_seconds is not None else "",
        ]
        writer.writerow([_csv_safe(cell) for cell in row])

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="detections.csv"'},
    )
