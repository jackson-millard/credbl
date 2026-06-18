"""Update upload rows with address resolution results."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import uuid
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from credbl_ai_extract.backend.db.session import database_url_async
from credbl_ai_extract.backend.property_resolution import PropertyResolutionResult

logger = logging.getLogger(__name__)


async def update_upload_property_resolution_async(
    *,
    upload_id: Optional[uuid.UUID],
    org_id: str,
    content_sha256: Optional[str],
    resolution: PropertyResolutionResult,
) -> bool:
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
                "update_upload_property_resolution_no_row org=%s upload_id=%s",
                org_id,
                upload_id,
            )
            return False

        async with engine.begin() as conn:
            result = await conn.execute(
                text(
                    "UPDATE uploads SET "
                    "property_id = :property_id, "
                    "resolved_canonical_address = :canonical, "
                    "address_key = :address_key, "
                    "latitude = :latitude, "
                    "longitude = :longitude, "
                    "property_resolution_status = :status, "
                    "property_resolver = :resolver "
                    "WHERE id = :id"
                ),
                {
                    "property_id": resolution.property_id,
                    "canonical": resolution.resolved_canonical_address,
                    "address_key": resolution.address_key,
                    "latitude": resolution.latitude,
                    "longitude": resolution.longitude,
                    "status": resolution.property_resolution_status,
                    "resolver": resolution.property_resolver,
                    "id": uid,
                },
            )
            if result.rowcount == 0:
                logger.warning(
                    "update_upload_property_resolution_zero_rows org=%s upload_id=%s",
                    org_id,
                    uid,
                )
                return False
            logger.info(
                "update_upload_property_resolution_ok org=%s upload_id=%s status=%s property_id=%s",
                org_id,
                uid,
                resolution.property_resolution_status,
                resolution.property_id,
            )
            return True
    finally:
        await engine.dispose()


def update_upload_property_resolution_sync(
    *,
    upload_id: Optional[uuid.UUID],
    org_id: str,
    content_sha256: Optional[str],
    resolution: PropertyResolutionResult,
) -> bool:
    def _run() -> bool:
        return asyncio.run(
            update_upload_property_resolution_async(
                upload_id=upload_id,
                org_id=org_id,
                content_sha256=content_sha256,
                resolution=resolution,
            )
        )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run).result()
