"""Sync Postgres access for canonical properties."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from credbl_ai_extract.backend.db.session import database_url_async

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PropertyRow:
    property_id: str
    org_id: str
    address_key: str
    canonical_address: str
    city: str | None
    state: str | None
    zip: str | None
    latitude: float | None
    longitude: float | None
    resolver: str
    resolution_status: str


async def get_property_by_address_key_async(
    *,
    org_id: str,
    address_key: str,
) -> Optional[PropertyRow]:
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT property_id, org_id, address_key, canonical_address, "
                    "city, state, zip, latitude, longitude, resolver, resolution_status "
                    "FROM properties WHERE org_id = :org_id AND address_key = :address_key "
                    "LIMIT 1"
                ),
                {"org_id": org_id, "address_key": address_key},
            )
            row = result.first()
            if row is None:
                return None
            return PropertyRow(
                property_id=row[0],
                org_id=row[1],
                address_key=row[2],
                canonical_address=row[3],
                city=row[4],
                state=row[5],
                zip=row[6],
                latitude=row[7],
                longitude=row[8],
                resolver=row[9],
                resolution_status=row[10],
            )
    finally:
        await engine.dispose()


async def create_property_async(
    *,
    property_id: str,
    org_id: str,
    address_key: str,
    canonical_address: str,
    city: str | None,
    state: str | None,
    zip: str | None,
    latitude: float | None,
    longitude: float | None,
    resolver: str,
) -> PropertyRow:
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO properties "
                    "(property_id, org_id, address_key, canonical_address, city, state, zip, "
                    "latitude, longitude, resolver, resolution_status) "
                    "VALUES "
                    "(:property_id, :org_id, :address_key, :canonical_address, :city, :state, :zip, "
                    ":latitude, :longitude, :resolver, 'resolved')"
                ),
                {
                    "property_id": property_id,
                    "org_id": org_id,
                    "address_key": address_key,
                    "canonical_address": canonical_address,
                    "city": city,
                    "state": state,
                    "zip": zip,
                    "latitude": latitude,
                    "longitude": longitude,
                    "resolver": resolver,
                },
            )
        return PropertyRow(
            property_id=property_id,
            org_id=org_id,
            address_key=address_key,
            canonical_address=canonical_address,
            city=city,
            state=state,
            zip=zip,
            latitude=latitude,
            longitude=longitude,
            resolver=resolver,
            resolution_status="resolved",
        )
    finally:
        await engine.dispose()


async def list_properties_for_org_async(*, org_id: str) -> list[dict[str, str]]:
    url = database_url_async()
    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT property_id, canonical_address "
                    "FROM properties WHERE org_id = :org_id "
                    "ORDER BY canonical_address ASC"
                ),
                {"org_id": org_id},
            )
            rows = result.all()
            return [
                {
                    "property_id": row[0],
                    "property_address": row[1],
                }
                for row in rows
                if row[1]
            ]
    finally:
        await engine.dispose()


def _run_sync(coro):  # noqa: ANN001
    def _run() -> object:
        return asyncio.run(coro)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run).result()


def get_property_by_address_key_sync(*, org_id: str, address_key: str) -> Optional[PropertyRow]:
    return _run_sync(get_property_by_address_key_async(org_id=org_id, address_key=address_key))


def create_property_sync(
    *,
    property_id: str,
    org_id: str,
    address_key: str,
    canonical_address: str,
    city: str | None,
    state: str | None,
    zip: str | None,
    latitude: float | None,
    longitude: float | None,
    resolver: str,
) -> PropertyRow:
    return _run_sync(
        create_property_async(
            property_id=property_id,
            org_id=org_id,
            address_key=address_key,
            canonical_address=canonical_address,
            city=city,
            state=state,
            zip=zip,
            latitude=latitude,
            longitude=longitude,
            resolver=resolver,
        )
    )


def list_properties_for_org_sync(*, org_id: str) -> list[dict[str, str]]:
    return _run_sync(list_properties_for_org_async(org_id=org_id))
