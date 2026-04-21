from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from urllib.parse import quote_plus

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

_engine = None
_session_factory = None

logger = logging.getLogger(__name__)


def database_url_async() -> str:
    # Prefer PG* variables because credentials from Secrets Manager may include
    # special characters that are unsafe in raw URLs unless encoded.
    host = os.getenv("PGHOST", "").strip()
    user = os.getenv("PGUSER", "").strip()
    password = os.getenv("PGPASSWORD")
    db = os.getenv("PGDATABASE", "").strip()
    port = os.getenv("PGPORT", "5432").strip()
    if host and user and password is not None and db:
        return (
            f"postgresql+asyncpg://{quote_plus(user)}:{quote_plus(password)}"
            f"@{host}:{port}/{db}"
        )

    raw = (os.getenv("CREDBL_DATABASE_URL") or os.getenv("DATABASE_URL") or "").strip()
    if raw:
        if raw.startswith("postgresql://") and "asyncpg" not in raw.split("://", 1)[0]:
            raw = raw.replace("postgresql://", "postgresql+asyncpg://", 1)
        elif raw.startswith("postgres://"):
            raw = raw.replace("postgres://", "postgresql+asyncpg://", 1)
        return raw

    raise RuntimeError(
        "Set PGHOST/PGUSER/PGPASSWORD/PGDATABASE (recommended), or "
        "CREDBL_DATABASE_URL / DATABASE_URL (and optional PGPORT)."
    )


async def init_db() -> None:
    global _engine, _session_factory
    url = database_url_async()
    _engine = create_async_engine(url, pool_pre_ping=True)
    _session_factory = async_sessionmaker(
        _engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    host = os.getenv("PGHOST", "").strip()
    db = os.getenv("PGDATABASE", "").strip()
    if host and db:
        logger.info("Database pool ready (host=%s database=%s).", host, db)
    else:
        logger.info("Database pool ready (async URL from CREDBL_DATABASE_URL / DATABASE_URL).")


async def close_db() -> None:
    global _engine, _session_factory
    if _engine is not None:
        logger.info("Disposing database connection pool.")
        await _engine.dispose()
    _engine = None
    _session_factory = None


def session_factory():
    if _session_factory is None:
        raise RuntimeError("Database not initialized (call init_db in app lifespan).")
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    factory = session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
