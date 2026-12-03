"""Request/response schemas for upload and detection endpoints.

Coordinate convention (docs/REQUIREMENTS.md section 4): bounding boxes are
pixel coordinates in the source image/frame space, origin top-left,
``x1/y1`` = top-left corner, ``x2/y2`` = bottom-right corner. Confidence is
model prediction confidence, never a severity score.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    id: int
    class_label: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    bbox: BBox
    frame_index: int | None = None  # null for still images
    timestamp_seconds: float | None = None


class DetectionSummary(BaseModel):
    total_detections: int
    crack: int
    pothole: int


class ImageUploadOut(BaseModel):
    """POST /api/v1/uploads/image response (docs/API_CONTRACT.md section 2)."""

    upload_id: int
    job_id: str
    status: str
    summary: DetectionSummary
    original_media_url: str
    annotated_media_url: str
    detections: list[DetectionOut]
