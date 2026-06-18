"""Resolve original upload filename from Postgres (multi-tenant: org_id + s3_key)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import uuid
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from credbl_ai_extract.backend.db.session import database_url_async

logger = logging.getLogger(__name__)


async def fetch_upload_file_name_async(*, org_id: str, s3_key: str) -> Optional[str]:
    """Return ``file_name`` for one upload row scoped by org and S3 key."""
    org = org_id.strip()
    key = s3_key.strip()
    if not org or not key:
        return None
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            r = await conn.execute(
                text(
                    "SELECT file_name FROM uploads "
                    "WHERE org_id = :org_id AND s3_key = :s3_key LIMIT 1"
                ),
                {"org_id": org, "s3_key": key},
            )
            row = r.first()
            if not row or row[0] is None:
                return None
            name = str(row[0]).strip()
            return name or None
    finally:
        await engine.dispose()


async def fetch_upload_property_id_async(
    *,
    org_id: str,
    upload_id: uuid.UUID | None = None,
    content_sha256: str | None = None,
    s3_key: str | None = None,
) -> Optional[str]:
    """Return ``property_id`` for one upload row (by id, sha256, or org+s3_key)."""
    org = org_id.strip()
    if not org:
        return None
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            if upload_id is not None:
                r = await conn.execute(
                    text("SELECT property_id FROM uploads WHERE id = :id LIMIT 1"),
                    {"id": upload_id},
                )
            elif content_sha256:
                r = await conn.execute(
                    text(
                        "SELECT property_id FROM uploads WHERE org_id = :org_id "
                        "AND content_sha256 = :sha LIMIT 1"
                    ),
                    {"org_id": org, "sha": content_sha256.strip()},
                )
            elif s3_key and s3_key.strip():
                r = await conn.execute(
                    text(
                        "SELECT property_id FROM uploads WHERE org_id = :org_id "
                        "AND s3_key = :s3_key LIMIT 1"
                    ),
                    {"org_id": org, "s3_key": s3_key.strip()},
                )
            else:
                return None
            row = r.first()
            if not row or row[0] is None:
                return None
            pid = str(row[0]).strip()
            return pid or None
    finally:
        await engine.dispose()


def _run_sync_lookup(coro_factory, *, log_label: str, org_id: str, detail: str):  # noqa: ANN001
    def _run():  # noqa: ANN001
        return asyncio.run(coro_factory())

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return _run()
        except Exception:  # pragma: no cover
            logger.exception("%s failed org_id=%s %s", log_label, org_id, detail)
            return None
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                return pool.submit(_run).result()
            except Exception:  # pragma: no cover
                logger.exception("%s failed org_id=%s %s", log_label, org_id, detail)
                return None


def fetch_upload_property_id_sync(
    *,
    org_id: str,
    upload_id: uuid.UUID | None = None,
    content_sha256: str | None = None,
    s3_key: str | None = None,
) -> Optional[str]:
    """Sync wrapper for worker / CLI (safe inside or outside a running event loop)."""
    detail = f"upload_id={upload_id} sha_prefix={(content_sha256 or '')[:12]}"
    return _run_sync_lookup(
        lambda: fetch_upload_property_id_async(
            org_id=org_id,
            upload_id=upload_id,
            content_sha256=content_sha256,
            s3_key=s3_key,
        ),
        log_label="upload_property_id lookup",
        org_id=org_id,
        detail=detail,
    )


def fetch_upload_file_name_sync(*, org_id: str, s3_key: str) -> Optional[str]:
    """Sync wrapper for worker / CLI (safe inside or outside a running event loop)."""

    def _run() -> Optional[str]:
        return asyncio.run(fetch_upload_file_name_async(org_id=org_id, s3_key=s3_key))

    detail = f"s3_key_prefix={(s3_key[:80] + '…') if len(s3_key) > 80 else s3_key}"
    return _run_sync_lookup(
        _run,
        log_label="upload_file_name lookup",
        org_id=org_id,
        detail=detail,
    )
