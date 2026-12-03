"""FastAPI application factory and entrypoint.

Run from ``backend/``::

    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.db import get_session_factory, init_db
from app.models import utcnow
from app.repositories.jobs import fail_interrupted_jobs
from app.routes import dashboard, health, history, jobs, media, reports, uploads
from app.services.storage import ensure_storage_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def _fail_interrupted_jobs() -> None:
    """Surface jobs left queued/processing by a previous run as failed."""
    session = get_session_factory()()
    try:
        count = fail_interrupted_jobs(session, failed_at=utcnow())
        session.commit()
        if count:
            logging.getLogger("roadwatch").info(
                "Marked %d interrupted job(s) as failed on startup", count
            )
    finally:
        session.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create database tables and storage folders before serving requests."""
    init_db()
    ensure_storage_dirs()
    _fail_interrupted_jobs()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Local-first road damage detection (crack / pothole) MVP.",
        lifespan=lifespan,
    )

    # Local-only CORS: the Vite dev server origin, no wildcard + credentials.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(dashboard.router)
    app.include_router(media.router)
    app.include_router(uploads.router)
    app.include_router(history.router)
    app.include_router(jobs.router)
    app.include_router(reports.router)
    return app


app = create_app()
