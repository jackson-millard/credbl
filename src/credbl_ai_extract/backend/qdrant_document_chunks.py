"""Qdrant helpers for document-scoped chunk delete and payload indexes (reindex / migration)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.exceptions import UnexpectedResponse

logger = logging.getLogger(__name__)


def qdrant_client_from_env() -> QdrantClient:
    """Build a Qdrant client from ``CREDBL_VECTORDB_URL`` and optional ``QDRANT_API_KEY``."""
    url = os.getenv("CREDBL_VECTORDB_URL", "http://localhost:6333").strip()
    if not url:
        raise RuntimeError("Missing CREDBL_VECTORDB_URL.")
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    kwargs: Dict[str, Any] = {"url": url}
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _ensure_keyword_payload_index(
    client: QdrantClient,
    collection_name: str,
    field_name: str,
) -> None:
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
        )
        logger.info(
            "Created Qdrant payload index on %s (keyword) for collection %s",
            field_name,
            collection_name,
        )
    except UnexpectedResponse as exc:
        body = exc.content.decode("utf-8", errors="replace").lower()
        if exc.status_code in (400, 409) and (
            "already" in body
            or "duplicate" in body
            or "exist" in body and "index" in body
        ):
            return
        raise


def ensure_ingestion_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """
    Keyword indexes for filtered deletes and org/property-scoped search.
    Qdrant Cloud often requires payload indexes for filtered operations.
    """
    _ensure_keyword_payload_index(client, collection_name, "org_id")
    _ensure_keyword_payload_index(client, collection_name, "object_id")
    _ensure_keyword_payload_index(client, collection_name, "property_id")
    _ensure_keyword_payload_index(client, collection_name, "property_address")
    _ensure_keyword_payload_index(client, collection_name, "address_key")
    _ensure_keyword_payload_index(client, collection_name, "chunk_id")
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="is_table",
            field_schema=qdrant_models.PayloadSchemaType.BOOL,
        )
        logger.info(
            "Created Qdrant payload index on is_table (bool) for collection %s",
            collection_name,
        )
    except UnexpectedResponse as exc:
        body = exc.content.decode("utf-8", errors="replace").lower()
        if exc.status_code in (400, 409) and (
            "already" in body
            or "duplicate" in body
            or "exist" in body and "index" in body
        ):
            pass
        else:
            raise


def list_properties_for_org(
    client: QdrantClient,
    collection_name: str,
    *,
    org_id: str,
    page_limit: int = 256,
    max_points: int = 20_000,
) -> list[dict[str, str]]:
    """Return distinct property_id/property_address pairs for one org from payload metadata."""
    flt = qdrant_models.Filter(
        must=[
            qdrant_models.FieldCondition(
                key="org_id",
                match=qdrant_models.MatchValue(value=org_id),
            )
        ]
    )
    offset = None
    scanned = 0
    by_id: Dict[str, str] = {}
    by_address: Dict[str, str] = {}

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=flt,
            with_vectors=False,
            with_payload=["property_id", "property_address"],
            limit=page_limit,
            offset=offset,
        )
        if not points:
            break
        for point in points:
            payload = getattr(point, "payload", {}) or {}
            pid = str(payload.get("property_id") or "").strip()
            paddr = str(payload.get("property_address") or "").strip()
            if pid:
                if pid not in by_id:
                    by_id[pid] = paddr
                elif not by_id[pid] and paddr:
                    by_id[pid] = paddr
            elif paddr and paddr not in by_address:
                by_address[paddr] = paddr
        scanned += len(points)
        if scanned >= max_points or next_offset is None:
            break
        offset = next_offset

    rows: list[dict[str, str]] = [
        {"property_id": pid, "property_address": addr}
        for pid, addr in by_id.items()
    ]
    rows.extend(
        {"property_id": "", "property_address": addr}
        for addr in by_address.keys()
    )
    rows.sort(key=lambda r: ((r.get("property_address") or "").lower(), (r.get("property_id") or "")))
    logger.info(
        "Qdrant properties list org=%s collection=%s scanned=%d distinct=%d",
        org_id,
        collection_name,
        scanned,
        len(rows),
    )
    return rows


def delete_chunks_for_s3_object(
    client: QdrantClient,
    collection_name: str,
    *,
    org_id: str,
    object_id: str,
) -> None:
    """Remove all points for one S3 object (must match worker payload: org_id + object_id)."""
    flt = qdrant_models.Filter(
        must=[
            qdrant_models.FieldCondition(
                key="org_id",
                match=qdrant_models.MatchValue(value=org_id),
            ),
            qdrant_models.FieldCondition(
                key="object_id",
                match=qdrant_models.MatchValue(value=object_id),
            ),
        ]
    )
    result = client.delete(collection_name=collection_name, points_selector=flt, wait=True)
    n = getattr(result, "status", None)
    logger.info(
        "Qdrant delete org_id=%s object_id=%s collection=%s result=%s",
        org_id,
        object_id,
        collection_name,
        n,
    )
