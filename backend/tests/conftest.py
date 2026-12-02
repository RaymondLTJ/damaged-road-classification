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

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402


@pytest.fixture()
def tmp_storage(tmp_path: Path) -> Path:
    """A fresh storage root for a single test."""
    root = tmp_path / "storage"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture()
def client() -> TestClient:
    """TestClient with lifespan run (creates tables and storage dirs)."""
    with TestClient(create_app()) as test_client:
        yield test_client


def make_upload_file(filename: str, content: bytes = b"fake-bytes") -> object:
    """Build an in-memory Starlette UploadFile for service tests."""
    from fastapi import UploadFile

    return UploadFile(file=io.BytesIO(content), filename=filename)
