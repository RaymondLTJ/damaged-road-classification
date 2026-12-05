"""Shared test fixtures.

Environment variables are set *before* importing the app so settings point at
a temporary storage root and database instead of the real ones.
"""
from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="roadwatch-tests-"))
os.environ["STORAGE_ROOT"] = str(_TMP_ROOT / "storage")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_ROOT / 'test.db'}"
os.environ["MODEL_PATH"] = str(_TMP_ROOT / "models" / "best.pt")
# Small limits so the FILE_TOO_LARGE tests do not need huge fixtures.
os.environ["MAX_IMAGE_SIZE_MB"] = "1"
os.environ["MAX_VIDEO_SIZE_MB"] = "1"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import create_app  # noqa: E402


@pytest.fixture()
def app():
    """Fresh application instance (dependency overrides are per-test safe)."""
    return create_app()


@pytest.fixture()
def client(app) -> TestClient:
    """TestClient with lifespan run (creates tables and storage dirs)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def tmp_storage(tmp_path: Path) -> Path:
    """A fresh storage root for a single test."""
    root = tmp_path / "storage"
    root.mkdir(parents=True, exist_ok=True)
    return root


def make_upload_file(filename: str, content: bytes = b"fake-bytes") -> object:
    """Build an in-memory Starlette UploadFile for service tests."""
    from fastapi import UploadFile

    return UploadFile(file=io.BytesIO(content), filename=filename)


def image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (64, 64)) -> bytes:
    """Small valid image bytes for endpoint tests."""
    buffer = io.BytesIO()
    Image.new("RGB", size, (110, 110, 110)).save(buffer, fmt)
    return buffer.getvalue()


def _encode_video(suffix: str, fourcc: str, seconds: float, fps: float,
                  size: tuple[int, int]) -> bytes:
    """Encode solid-gray frames with the given container/codec, return bytes."""
    import uuid

    import cv2
    import numpy as np

    tmp = _TMP_ROOT / f"video_{uuid.uuid4().hex}{suffix}"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert writer.isOpened(), f"OpenCV {fourcc}/{suffix} encoder unavailable"
    try:
        for index in range(int(seconds * fps)):
            frame = np.full((size[1], size[0], 3), (index * 7) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    try:
        return tmp.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)


def video_bytes(seconds: float = 2.0, fps: float = 8.0, size: tuple[int, int] = (64, 64)) -> bytes:
    """Small valid MP4 (solid gray frames) for endpoint tests.

    2 s at 8 fps = 16 frames; with the default 1.0 s sampling interval the
    worker samples frames 0 and 8 (2 samples total).
    """
    return _encode_video(".mp4", "mp4v", seconds, fps, size)


def webm_bytes(seconds: float = 2.0, fps: float = 8.0, size: tuple[int, int] = (64, 64)) -> bytes:
    """Small valid WebM (VP8 frames), same sampling expectations as MP4."""
    return _encode_video(".webm", "VP80", seconds, fps, size)
