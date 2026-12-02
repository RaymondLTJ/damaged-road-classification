"""GET /health — application, database, and model availability status."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.db import database_ok
from app.schemas import HealthOut

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(settings: Settings = Depends(get_settings)) -> HealthOut:
    """Health stays 200 even when the model file is missing (docs/API_CONTRACT.md)."""
    return HealthOut(
        status="ok",
        database="ok" if database_ok() else "error",
        model_available=settings.model_available,
        model_name=settings.model_path.name,
    )
