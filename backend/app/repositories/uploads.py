"""Repository for ``uploads`` rows."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Upload


def add_upload(
    session: Session,
    *,
    original_filename: str,
    stored_filename: str,
    file_type: str,
    mime_type: str,
    file_path: str,
    file_size_bytes: int,
    road_name: str | None = None,
    city: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    notes: str | None = None,
) -> Upload:
    """Insert one upload row and return it (id assigned on flush)."""
    upload = Upload(
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_type=file_type,
        mime_type=mime_type,
        file_path=file_path,
        file_size_bytes=file_size_bytes,
        road_name=road_name,
        city=city,
        latitude=latitude,
        longitude=longitude,
        notes=notes,
    )
    session.add(upload)
    session.flush()
    return upload


def get_upload(session: Session, upload_id: int) -> Upload | None:
    return session.scalar(select(Upload).where(Upload.id == upload_id))
