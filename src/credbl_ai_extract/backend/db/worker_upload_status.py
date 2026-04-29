"""Async PG updates for the SQS worker and sync callers (including nested event loops)."""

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


async def update_upload_ingestion_async(
    *,
    upload_id: Optional[uuid.UUID],
    org_id: str,
    content_sha256: Optional[str],
    ingestion_status: str,
    ingestion_error: str | None = None,
    ingestion_error_code: str | None = None,
) -> bool:
    """Set ingestion status for one upload row (by id, or resolve id from org + sha)."""
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        uid = upload_id
        if uid is None and content_sha256:
            async with engine.connect() as conn:
                r = await conn.execute(
                    text(
                        "SELECT id FROM uploads WHERE org_id = :org "
                        "AND content_sha256 = :sha LIMIT 1"
                    ),
                    {"org": org_id, "sha": content_sha256},
                )
                row = r.first()
                uid = row[0] if row else None
        if uid is None:
            logger.warning(
                "update_upload_ingestion_no_row org=%s upload_id=%s sha256_prefix=%s",
                org_id,
                upload_id,
                (content_sha256 or "")[:12] if content_sha256 else "",
            )
            return False
        async with engine.begin() as conn:
            result = await conn.execute(
                text(
                    "UPDATE uploads SET ingestion_status = :st, "
                    "ingestion_error = :err, ingestion_error_code = :ecode "
                    "WHERE id = :id"
                ),
                {
                    "st": ingestion_status,
                    "err": ingestion_error,
                    "ecode": ingestion_error_code,
                    "id": uid,
                },
            )
            if result.rowcount == 0:
                logger.warning(
                    "update_upload_ingestion_zero_rows org=%s upload_id=%s status=%s",
                    org_id,
                    uid,
                    ingestion_status,
                )
                return False
            logger.info(
                "update_upload_ingestion_ok org=%s upload_id=%s status=%s",
                org_id,
                uid,
                ingestion_status,
            )
            return True
    finally:
        await engine.dispose()


def update_upload_ingestion_sync(
    *,
    upload_id: Optional[uuid.UUID],
    org_id: str,
    content_sha256: Optional[str],
    ingestion_status: str,
    ingestion_error: str | None = None,
    ingestion_error_code: str | None = None,
) -> bool:
    """Run async PG update; safe from sync code or from inside an existing event loop."""

    def _run() -> bool:
        return asyncio.run(
            update_upload_ingestion_async(
                upload_id=upload_id,
                org_id=org_id,
                content_sha256=content_sha256,
                ingestion_status=ingestion_status,
                ingestion_error=ingestion_error,
                ingestion_error_code=ingestion_error_code,
            )
        )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run()
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_run).result()
