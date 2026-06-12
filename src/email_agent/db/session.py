"""Engine + session helpers for the local SQLite store."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from email_agent.config import Settings, get_settings

_engine: Engine | None = None
_Session: sessionmaker[Session] | None = None


def _build_engine(settings: Settings) -> Engine:
    settings.ensure_dirs()
    url = f"sqlite:///{Path(settings.db_path).as_posix()}"
    engine = create_engine(url, future=True)

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _record):  # noqa: ANN001
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=5000")  # wait, don't fail, under web+background contention
        cur.close()

    return engine


def get_engine(settings: Settings | None = None) -> Engine:
    global _engine, _Session
    if _engine is None:
        _engine = _build_engine(settings or get_settings())
        _Session = sessionmaker(bind=_engine, future=True, expire_on_commit=False)
    return _engine


def init_db(settings: Settings | None = None) -> Engine:
    """Create missing tables and upgrade legacy (single-user) schemas."""
    from email_agent.db.migrate import ensure_schema, migrate_vector_stores

    settings = settings or get_settings()
    engine = get_engine(settings)
    ensure_schema(engine)
    migrate_vector_stores(engine, settings)
    return engine


@contextmanager
def session_scope(settings: Settings | None = None) -> Iterator[Session]:
    """Transactional session scope: commit on success, roll back on error."""
    get_engine(settings)
    assert _Session is not None
    session = _Session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine() -> None:
    """Drop cached engine/session (used by tests that switch databases)."""
    global _engine, _Session
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _Session = None
