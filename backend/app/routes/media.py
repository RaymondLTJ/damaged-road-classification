"""Controlled media serving: only files inside the storage root are readable."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.core.errors import AppError, ErrorCodes
from app.services.storage import resolve_within_storage

router = APIRouter(tags=["media"])


@router.get("/media/{file_path:path}")
def serve_media(file_path: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Serve one stored file. Traversal outside the storage root is rejected."""
    path = resolve_within_storage(settings.storage_root, file_path)
    if not path.is_file():
        raise AppError(ErrorCodes.NOT_FOUND, "Media file not found.", 404)
    return FileResponse(path)
