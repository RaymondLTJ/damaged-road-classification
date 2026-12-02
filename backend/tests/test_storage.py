"""Storage service tests: filename sanitization, containment, limits."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import AppError, ErrorCodes
from app.services.storage import (
    media_url,
    resolve_within_storage,
    sanitize_display_filename,
    save_upload,
)
from tests.conftest import make_upload_file


def test_sanitize_strips_directories() -> None:
    assert sanitize_display_filename("../../etc/passwd") == "passwd"
    assert sanitize_display_filename("C:\\Users\\me\\road.jpg") == "road.jpg"


def test_sanitize_replaces_unsafe_characters() -> None:
    assert sanitize_display_filename("my road (final)!.jpg") == "my_road_final_.jpg"


def test_sanitize_rejects_empty_name() -> None:
    with pytest.raises(AppError) as excinfo:
        sanitize_display_filename("///")
    assert excinfo.value.code == ErrorCodes.INVALID_MEDIA_FILE


def test_resolve_accepts_path_inside_root(tmp_storage: Path) -> None:
    target = tmp_storage / "uploads" / "images" / "a.jpg"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    resolved = resolve_within_storage(tmp_storage, "uploads/images/a.jpg")
    assert resolved == target.resolve()


@pytest.mark.parametrize(
    "attack",
    ["../secret.txt", "uploads/../../secret.txt", "..\\secret.txt", "/etc/passwd"],
)
def test_resolve_rejects_traversal(tmp_storage: Path, attack: str) -> None:
    with pytest.raises(AppError) as excinfo:
        resolve_within_storage(tmp_storage, attack)
    assert excinfo.value.code == ErrorCodes.STORAGE_ERROR


def test_save_upload_writes_unique_file(tmp_path: Path) -> None:
    settings = Settings(
        storage_root=tmp_path / "storage",
        database_url=f"sqlite:///{tmp_path / 'x.db'}",
        model_path=tmp_path / "best.pt",
    )
    relative, stored, size = save_upload(
        make_upload_file("road.jpg", b"0123456789"),
        subfolder="uploads/images",
        allowed_extensions=settings.allowed_image_extensions,
        max_bytes=1024,
        settings=settings,
    )
    assert relative == f"uploads/images/{stored}"
    assert stored.endswith(".jpg")
    assert size == 10
    assert (settings.storage_root / relative).read_bytes() == b"0123456789"


def test_save_upload_rejects_bad_extension(tmp_path: Path) -> None:
    settings = Settings(
        storage_root=tmp_path / "storage",
        database_url=f"sqlite:///{tmp_path / 'x.db'}",
        model_path=tmp_path / "best.pt",
    )
    with pytest.raises(AppError) as excinfo:
        save_upload(
            make_upload_file("movie.gif"),
            subfolder="uploads/images",
            allowed_extensions=settings.allowed_image_extensions,
            max_bytes=1024,
            settings=settings,
        )
    assert excinfo.value.code == ErrorCodes.UNSUPPORTED_MEDIA_TYPE
    assert excinfo.value.status == 415


def test_save_upload_rejects_oversized_file(tmp_path: Path) -> None:
    settings = Settings(
        storage_root=tmp_path / "storage",
        database_url=f"sqlite:///{tmp_path / 'x.db'}",
        model_path=tmp_path / "best.pt",
    )
    with pytest.raises(AppError) as excinfo:
        save_upload(
            make_upload_file("big.jpg", b"x" * 100),
            subfolder="uploads/images",
            allowed_extensions=settings.allowed_image_extensions,
            max_bytes=50,
            settings=settings,
        )
    assert excinfo.value.code == ErrorCodes.FILE_TOO_LARGE
    assert excinfo.value.status == 413
    # No partial file left behind.
    uploads_dir = settings.storage_root / "uploads" / "images"
    assert list(uploads_dir.iterdir()) == []


def test_media_url_is_relative_to_api() -> None:
    assert media_url("uploads/images/abc.jpg") == "/media/uploads/images/abc.jpg"
    assert media_url("\\uploads\\images\\abc.jpg") == "/media/uploads/images/abc.jpg"
