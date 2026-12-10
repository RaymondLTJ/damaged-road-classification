"""Application settings, loaded from environment variables.

The environment variable names match ``.env.example`` exactly (e.g.
``MAX_IMAGE_SIZE_MB`` sets ``max_image_size_mb``). Relative paths are resolved
against the ``backend/`` directory so the app behaves the same no matter which
folder uvicorn was started from.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# This file lives at backend/app/core/config.py -> parents[2] is backend/.
BACKEND_DIR = Path(__file__).resolve().parents[2]


def _resolve_path(value: str | Path) -> Path:
    """Turn a possibly-relative path into an absolute path under backend/."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path.resolve()


def _sqlite_url(url: str) -> str:
    """Make relative sqlite:// URLs absolute so startup does not depend on cwd."""
    prefix = "sqlite:///"
    if url.startswith(prefix):
        raw = url[len(prefix) :]
        if raw and not Path(raw).is_absolute():
            raw = str((BACKEND_DIR / raw).resolve())
        return prefix + raw
    return url


class Settings(BaseSettings):
    """Runtime configuration (see docs/ARCHITECTURE.md and .env.example)."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "RoadWatch Indonesia"
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    frontend_origin: str = "http://localhost:5173"

    # Local database
    database_url: str = "sqlite:///./database/roadwatch.db"

    # Local storage
    storage_root: Path = BACKEND_DIR / "storage"
    max_image_size_mb: int = Field(default=15, gt=0)
    max_video_size_mb: int = Field(default=250, gt=0)
    max_video_duration_seconds: int = Field(default=300, gt=0)

    # YOLO model and inference
    model_path: Path = BACKEND_DIR / "models" / "best.pt"
    # Re-measure this on the new validation split once a new model exists; 0.25
    # is ultralytics' default, not a measured operating point.
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    image_size: int = Field(default=640, gt=0)
    video_sampling_interval_seconds: float = Field(default=1.0, gt=0.0)
    video_max_side: int = Field(default=1280, gt=0)
    max_concurrent_video_jobs: int = Field(default=1, ge=1)

    # Optional RTSP demo only (Phase 6). Never commit real credentials.
    enable_rtsp_demo: bool = False
    rtsp_demo_url: str = "rtsp://127.0.0.1:8554/road-demo"

    # Input constraints (REQUIREMENTS.md section 3)
    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    # .webm is supported because the OpenCV build in backend/.venv was verified
    # to decode VP8/VP9 (see docs/REQUIREMENTS.md section 3).
    allowed_video_extensions: tuple[str, ...] = (".mp4", ".webm")

    def model_post_init(self, __context: object) -> None:
        # Resolve paths and the sqlite URL after env values have been applied.
        object.__setattr__(self, "storage_root", _resolve_path(self.storage_root))
        object.__setattr__(self, "model_path", _resolve_path(self.model_path))
        object.__setattr__(self, "database_url", _sqlite_url(self.database_url))

    # --- derived values -------------------------------------------------
    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @property
    def cors_origins(self) -> list[str]:
        return [self.frontend_origin]

    @property
    def model_available(self) -> bool:
        """True only when the configured weights file actually exists."""
        return self.model_path.is_file()

    @property
    def database_path(self) -> Path | None:
        """Filesystem path of the sqlite database, if the URL is sqlite."""
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix):
            return Path(self.database_url[len(prefix) :])
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance (one per process)."""
    return Settings()
