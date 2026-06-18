"""List distinct properties for map/filter UI from upload rows."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from credbl_ai_extract.backend.db.session import database_url_async

logger = logging.getLogger(__name__)


async def list_properties_from_uploads_async(*, org_id: str) -> list[dict[str, str]]:
    """Return one display address per distinct property_id for an org."""
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT DISTINCT ON (property_id) property_id, property_address "
                    "FROM uploads "
                    "WHERE org_id = :org_id AND property_id IS NOT NULL "
                    "AND property_address IS NOT NULL AND trim(property_address) <> '' "
                    "ORDER BY property_id, created_at DESC"
                ),
                {"org_id": org_id},
            )
            rows = result.all()
    finally:
        await engine.dispose()

    out: list[dict[str, str]] = []
    for row in rows:
        pid = str(row[0]).strip()
        addr = str(row[1]).strip()
        if not pid or not addr:
            continue
        out.append({"property_id": pid, "property_address": addr})
    out.sort(key=lambda r: r["property_address"].lower())
    logger.info("list_properties_from_uploads org=%s count=%d", org_id, len(out))
    return out


def list_properties_from_uploads_sync(*, org_id: str) -> list[dict[str, str]]:
    def _run() -> list[dict[str, str]]:
        return asyncio.run(list_properties_from_uploads_async(org_id=org_id))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run).result()
