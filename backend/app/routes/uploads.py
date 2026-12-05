"""Upload endpoints — request parsing and response mapping only."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db import get_db
from app.schemas.uploads import ImageUploadOut, VideoUploadOut
from app.services.image_pipeline import process_image_upload
from app.services.video_pipeline import process_video_upload

router = APIRouter(prefix="/api/v1", tags=["uploads"])


@router.post("/uploads/image", response_model=ImageUploadOut, status_code=201)
def upload_image(
    file: UploadFile = File(...),
    road_name: str | None = Form(None),
    city: str | None = Form(None),
    latitude: float | None = Form(None, ge=-90, le=90),
    longitude: float | None = Form(None, ge=-180, le=180),
    notes: str | None = Form(None),
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ImageUploadOut:
    """Validate, store, run detection, and return the annotated result."""
    payload = process_image_upload(
        file,
        session=session,
        settings=settings,
        road_name=road_name,
        city=city,
        latitude=latitude,
        longitude=longitude,
        notes=notes,
    )
    return ImageUploadOut(**payload)


@router.post("/uploads/video", response_model=VideoUploadOut, status_code=202)
def upload_video(
    file: UploadFile = File(...),
    sampling_interval_seconds: float | None = Form(None, gt=0),
    confidence_threshold: float | None = Form(None, ge=0, le=1),
    road_name: str | None = Form(None),
    city: str | None = Form(None),
    latitude: float | None = Form(None, ge=-90, le=90),
    longitude: float | None = Form(None, ge=-180, le=180),
    notes: str | None = Form(None),
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> VideoUploadOut:
    """Validate an MP4/WebM and queue it for background processing (202)."""
    payload = process_video_upload(
        file,
        session=session,
        settings=settings,
        sampling_interval_seconds=sampling_interval_seconds,
        confidence_threshold=confidence_threshold,
        road_name=road_name,
        city=city,
        latitude=latitude,
        longitude=longitude,
        notes=notes,
    )
    return VideoUploadOut(**payload)
