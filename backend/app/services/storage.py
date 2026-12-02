"""Local filesystem storage: safe uploads, path containment, media URLs.

Rules enforced here (NFR-006/NFR-007):
- the display filename is sanitized, never used as a path;
- the stored filename is generated server-side (uuid + validated extension);
- every resolved path must stay inside the configured storage root.
"""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.errors import AppError, ErrorCodes

logger = logging.getLogger("roadwatch.storage")

# Keep only characters that are safe in filenames on Windows and Unix.
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")

# Layout from docs/ARCHITECTURE.md section 7
MEDIA_SUBFOLDERS = (
    "uploads/images",
    "uploads/videos",
    "results/annotated_images",
    "results/annotated_frames",
    "reports",
    "temp",
)

_READ_CHUNK_BYTES = 1024 * 1024


def ensure_storage_dirs(settings: Settings | None = None) -> None:
    """Create the standard storage subfolders if they do not exist yet."""
    settings = settings or get_settings()
    for subfolder in MEDIA_SUBFOLDERS:
        (settings.storage_root / subfolder).mkdir(parents=True, exist_ok=True)


def sanitize_display_filename(raw: str, max_length: int = 200) -> str:
    """Strip directories and unsafe characters from a client-supplied name.

    The result is safe to show in the UI and to store as metadata; it is never
    used to build a filesystem path.
    """
    # Drop any directory part (both separators matter on Windows).
    name = Path(raw.replace("\\", "/")).name
    name = _UNSAFE_CHARS.sub("_", name).strip("._")
    if not name:
        raise AppError(
            ErrorCodes.INVALID_MEDIA_FILE,
            "The file name is not usable. Please rename the file and try again.",
            400,
        )
    if len(name) > max_length:
        suffix = Path(name).suffix[:10]
        name = name[: max_length - len(suffix)].rstrip("._") + suffix
    return name


def resolve_within_storage(root: Path, relative: str) -> Path:
    """Resolve *relative* against the storage root, rejecting any escape.

    Raises AppError(STORAGE_ERROR) for traversal attempts or absolute paths
    that land outside the root.
    """
    root_resolved = root.resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise AppError(
            ErrorCodes.STORAGE_ERROR,
            "Invalid media path.",
            400,
        )
    return candidate


def media_url(relative_path: str) -> str:
    """Public URL for a file stored under the storage root."""
    return "/media/" + relative_path.replace("\\", "/").lstrip("/")


def save_upload(
    file: UploadFile,
    *,
    subfolder: str,
    allowed_extensions: tuple[str, ...],
    max_bytes: int,
    settings: Settings | None = None,
) -> tuple[str, str, int]:
    """Stream an uploaded file into ``storage/<subfolder>/``.

    Returns ``(relative_path, stored_filename, size_bytes)``. Raises AppError
    with UNSUPPORTED_MEDIA_TYPE or FILE_TOO_LARGE on bad input, and removes any
    partially written file before propagating failures.
    """
    settings = settings or get_settings()
    original = sanitize_display_filename(file.filename or "")
    suffix = Path(original).suffix.lower()
    if suffix not in allowed_extensions:
        raise AppError(
            ErrorCodes.UNSUPPORTED_MEDIA_TYPE,
            "Unsupported file type. Allowed: " + ", ".join(sorted(allowed_extensions)),
            415,
            {"allowed_extensions": sorted(allowed_extensions)},
        )

    dest_dir = settings.storage_root / subfolder
    dest_dir.mkdir(parents=True, exist_ok=True)
    stored_name = uuid.uuid4().hex + suffix
    dest = dest_dir / stored_name

    size = 0
    try:
        with dest.open("wb") as handle:
            while True:
                chunk = file.file.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise AppError(
                        ErrorCodes.FILE_TOO_LARGE,
                        f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.",
                        413,
                        {"max_bytes": max_bytes},
                    )
                handle.write(chunk)
    except AppError:
        dest.unlink(missing_ok=True)
        raise
    except OSError as exc:
        dest.unlink(missing_ok=True)
        logger.error("Failed to write upload %s: %s", stored_name, exc)
        raise AppError(
            ErrorCodes.STORAGE_ERROR,
            "Could not save the uploaded file. Check free disk space and try again.",
            500,
        ) from exc

    if size == 0:
        dest.unlink(missing_ok=True)
        raise AppError(
            ErrorCodes.INVALID_MEDIA_FILE,
            "The uploaded file is empty.",
            400,
        )

    relative = dest.relative_to(settings.storage_root.resolve()).as_posix()
    return relative, stored_name, size
