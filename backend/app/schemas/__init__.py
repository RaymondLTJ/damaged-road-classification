"""Pydantic request/response schemas.

Route handlers and services share these shapes; add per-feature schema modules
here (e.g. ``uploads.py``) as later phases land.
"""
from __future__ import annotations

from pydantic import BaseModel


class HealthOut(BaseModel):
    """GET /health response (docs/API_CONTRACT.md section 1)."""

    status: str
    database: str
    model_available: bool
    model_name: str
