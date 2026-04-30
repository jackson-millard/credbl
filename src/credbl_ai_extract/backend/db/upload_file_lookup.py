"""Resolve original upload filename from Postgres (multi-tenant: org_id + s3_key)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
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


def fetch_upload_file_name_sync(*, org_id: str, s3_key: str) -> Optional[str]:
    """Sync wrapper for worker / CLI (safe inside or outside a running event loop)."""

    def _run() -> Optional[str]:
        return asyncio.run(fetch_upload_file_name_async(org_id=org_id, s3_key=s3_key))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return _run()
        except Exception:  # pragma: no cover
            logger.exception(
                "upload_file_name lookup failed org_id=%s s3_key_prefix=%s",
                org_id,
                (s3_key[:80] + "…") if len(s3_key) > 80 else s3_key,
            )
            return None
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                return pool.submit(_run).result()
            except Exception:  # pragma: no cover
                logger.exception(
                    "upload_file_name lookup failed org_id=%s s3_key_prefix=%s",
                    org_id,
                    (s3_key[:80] + "…") if len(s3_key) > 80 else s3_key,
                )
                return None
