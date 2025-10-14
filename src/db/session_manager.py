# src/db/session_manager.py
from __future__ import annotations

import time
import logging
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncGenerator, Optional

from celery.signals import worker_process_init, worker_process_shutdown
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from src.core.config import settings

# --- Synchronous (Blocking) SQLAlchemy Session for Celery Tasks ---
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

SYNC_DSN = getattr(settings, 'DATABASE_DSN_SYNC', None) or getattr(settings, 'DATABASE_DSN', None)
sync_engine = create_engine(
    str(SYNC_DSN),
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    pool_timeout=settings.DB_POOL_TIMEOUT,
    pool_recycle=settings.DB_POOL_RECYCLE,
    pool_pre_ping=settings.DB_POOL_PRE_PING
)
SyncSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=sync_engine
)
@contextmanager
def get_sync_db_session():
    """
    Context manager for synchronous SQLAlchemy session for celery & sync tasks.
    """
    db = SyncSessionLocal()
    try:
        yield db
    finally:
        db.close()


log = logging.getLogger(__name__)

_DB_ENGINE: Optional[AsyncEngine] = None
_SESSION_FACTORY: Optional[async_sessionmaker[AsyncSession]] = None


def _make_engine() -> AsyncEngine:
    """
    Create a new async engine bound to the current process.
    pool_pre_ping ensures dead connections are detected and refreshed.
    """
    return create_async_engine(
        str(settings.DATABASE_DSN),
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        pool_timeout=settings.DB_POOL_TIMEOUT,
        pool_recycle=settings.DB_POOL_RECYCLE,
        pool_pre_ping=settings.DB_POOL_PRE_PING,
        # echo=True,  # enable for SQL debug
    )


def _ensure_factory() -> None:
    global _DB_ENGINE, _SESSION_FACTORY
    if _DB_ENGINE is None or _SESSION_FACTORY is None:
        _DB_ENGINE = _make_engine()
        _SESSION_FACTORY = async_sessionmaker(
            bind=_DB_ENGINE,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        log.info("DB: lazily created engine and session factory.")


@worker_process_init.connect(weak=False)
def init_worker_db_connections(**_):
    """
    Fresh engine/factory per Celery worker process so the asyncpg pool
    is associated with the correct event loop lifecycle.
    """
    global _DB_ENGINE, _SESSION_FACTORY
    t = time.time()
    log.info("[%s] DB_INIT: Initializing database engine for worker process...", t)
    _DB_ENGINE = _make_engine()
    _SESSION_FACTORY = async_sessionmaker(
        bind=_DB_ENGINE, class_=AsyncSession, expire_on_commit=False
    )
    log.info("[%s] DB_INIT: Database engine initialized.", t)


@worker_process_shutdown.connect(weak=False)
def dispose_worker_db_connections(**_):
    """
    Dispose engine/pools cleanly when the worker process is shutting down.
    """
    global _DB_ENGINE, _SESSION_FACTORY
    try:
        if _DB_ENGINE is not None:
            # Dispose via sync facade; asyncpg connections are closed by the pool.
            _DB_ENGINE.sync_engine.dispose(close=False)
            log.info("DB: engine disposed on worker shutdown.")
    finally:
        _DB_ENGINE = None
        _SESSION_FACTORY = None


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Transactional scope with detailed logs (timestamped, like your original).
    Commits on success; rollbacks on error; always closes.
    """
    global _SESSION_FACTORY

    start = time.time()
    log.info("[%s] GET_DB_SESSION: Attempting to get session.", start)

    if _SESSION_FACTORY is None:
        log.warning("[%s] GET_DB_SESSION: session_factory missing; creating lazily.", start)
        _ensure_factory()

    assert _SESSION_FACTORY is not None, "Session factory could not be initialized"
    log.info("[%s] GET_DB_SESSION: Session factory found. Creating session.", start)
    session: AsyncSession = _SESSION_FACTORY()

    log.info("[%s] GET_DB_SESSION: Session object created. Entering 'try' block.", start)
    try:
        log.info("[%s] GET_DB_SESSION: Yielding session to task.", start)
        yield session
        log.info("[%s] GET_DB_SESSION: Task finished. Committing session.", start)
        await session.commit()
        log.info("[%s] GET_DB_SESSION: Commit successful.", start)
    except Exception:
        log.info("[%s] GET_DB_SESSION: Exception in task. Rolling back session.", start)
        try:
            await session.rollback()
            log.info("[%s] GET_DB_SESSION: Rollback successful.", start)
        except Exception:
            log.exception("[%s] GET_DB_SESSION: Rollback failed.", start)
        raise
    finally:
        log.info("[%s] GET_DB_SESSION: Entering 'finally' block. Closing session.", start)
        try:
            await session.close()
            log.info("[%s] GET_DB_SESSION: Session closed.", start)
        except Exception:
            log.exception("[%s] GET_DB_SESSION: Session close failed.", start)
