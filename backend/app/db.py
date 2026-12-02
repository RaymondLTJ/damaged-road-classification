"""SQLAlchemy engine, session factory, and schema creation.

The engine is created lazily on first use so tests can point the settings at a
temporary database before anything touches the disk.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative base shared by every ORM model."""


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Create (once) and return the application database engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        connect_args = {}
        if url.startswith("sqlite"):
            # Needed because FastAPI runs sync endpoints in a thread pool.
            connect_args = {"check_same_thread": False}
            db_path = settings.database_path
            if db_path is not None:
                db_path.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(url, connect_args=connect_args, future=True)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Create (once) and return the session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(), autoflush=False, expire_on_commit=False, future=True
        )
    return _session_factory


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one short-lived session per request."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def database_ok() -> bool:
    """Cheap liveness probe used by GET /health."""
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - health must never crash
        return False


def init_db() -> None:
    """Create storage/database directories and all tables (no-op if present)."""
    from app import models  # noqa: F401 - imports register the tables

    settings = get_settings()
    db_path = settings.database_path
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(get_engine())
