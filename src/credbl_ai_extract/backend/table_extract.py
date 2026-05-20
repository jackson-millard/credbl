"""List and parse table chunks from Qdrant for the Extract page."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from credbl_ai_extract.backend.html_table_grid import (
    html_table_to_xlsx_bytes,
    normalize_table_html,
)

logger = logging.getLogger(__name__)

SCROLL_BATCH_SIZE = 100
MAX_POINTS_SCANNED = 20_000
ALLOWED_PAGE_SIZES = (10, 25)

_HASH_STORAGE_NAME_RE = re.compile(r"^[a-f0-9]{64}\.(?:pdf|doc|docx|csv)$", re.IGNORECASE)

_LIST_PAYLOAD_KEYS = [
    "chunk_id",
    "property_id",
    "property_address",
    "city",
    "zip",
    "upload_file_name",
    "key",
    "object_id",
    "section_title",
    "table_df",
    "chunk_index",
    "is_table",
]

_DETAIL_PAYLOAD_KEYS = [
    "chunk_id",
    "property_id",
    "property_address",
    "city",
    "zip",
    "upload_file_name",
    "key",
    "object_id",
    "section_title",
    "table_df",
    "is_table",
    "org_id",
]


@dataclass(frozen=True)
class TableSummary:
    chunk_id: str
    property_id: str | None
    property_address: str
    city: str | None
    zip: str | None
    file_name: str
    section_title: str | None
    chunk_index: int

    def sort_key(self) -> tuple[str, int]:
        return (self.property_address.lower(), self.chunk_index)


def _is_hash_storage_filename(name: str) -> bool:
    return bool(_HASH_STORAGE_NAME_RE.match(name.strip()))


def resolve_file_name(payload: dict[str, Any]) -> str:
    upload_name = str(payload.get("upload_file_name") or "").strip()
    if upload_name:
        return upload_name
    raw = str(payload.get("key") or payload.get("object_id") or "").strip()
    if not raw:
        return ""
    trimmed = raw
    if trimmed.startswith("s3://"):
        trimmed = re.sub(r"^s3://[^/]+/", "", trimmed)
    parts = trimmed.replace("\\", "/").split("/")
    basename = parts[-1] if parts else trimmed
    if basename and not _is_hash_storage_filename(basename):
        return basename
    return basename or trimmed


def _table_df_nonempty(payload: dict[str, Any]) -> bool:
    table_df = payload.get("table_df")
    if table_df is None:
        return False
    return bool(str(table_df).strip())


def _coerce_chunk_index(payload: dict[str, Any]) -> int:
    raw = payload.get("chunk_index")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return 0


def _payload_to_summary(payload: dict[str, Any]) -> TableSummary | None:
    if not payload.get("is_table") or not _table_df_nonempty(payload):
        return None
    chunk_id = str(payload.get("chunk_id") or "").strip()
    if not chunk_id:
        return None
    return TableSummary(
        chunk_id=chunk_id,
        property_id=(str(payload.get("property_id") or "").strip() or None),
        property_address=str(payload.get("property_address") or "").strip(),
        city=(str(payload.get("city") or "").strip() or None),
        zip=(str(payload.get("zip") or "").strip() or None),
        file_name=resolve_file_name(payload),
        section_title=(str(payload.get("section_title") or "").strip() or None),
        chunk_index=_coerce_chunk_index(payload),
    )


def _scroll_filter_for_org(
    org_id: str,
    *,
    property_ids: list[str] | None = None,
    chunk_id: str | None = None,
) -> qdrant_models.Filter:
    must: list[qdrant_models.Condition] = [
        qdrant_models.FieldCondition(
            key="org_id",
            match=qdrant_models.MatchValue(value=org_id),
        ),
        qdrant_models.FieldCondition(
            key="is_table",
            match=qdrant_models.MatchValue(value=True),
        ),
    ]
    if chunk_id:
        must.append(
            qdrant_models.FieldCondition(
                key="chunk_id",
                match=qdrant_models.MatchValue(value=chunk_id),
            )
        )
    if property_ids:
        must.append(
            qdrant_models.FieldCondition(
                key="property_id",
                match=qdrant_models.MatchAny(any=property_ids),
            )
        )
    return qdrant_models.Filter(must=must)


def list_table_summaries_for_org(
    client: QdrantClient,
    collection_name: str,
    *,
    org_id: str,
    property_ids: list[str] | None = None,
    scroll_batch_size: int = SCROLL_BATCH_SIZE,
    max_points: int = MAX_POINTS_SCANNED,
) -> list[TableSummary]:
    """Scroll table chunks in Qdrant batches and return summary rows (no pandas)."""
    flt = _scroll_filter_for_org(org_id, property_ids=property_ids or None)
    offset = None
    scanned = 0
    summaries: list[TableSummary] = []

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=flt,
            limit=scroll_batch_size,
            offset=offset,
            with_payload=_LIST_PAYLOAD_KEYS,
            with_vectors=False,
        )
        if not points:
            break
        for point in points:
            payload = getattr(point, "payload", {}) or {}
            summary = _payload_to_summary(payload)
            if summary is not None:
                summaries.append(summary)
        scanned += len(points)
        if scanned >= max_points or next_offset is None:
            break
        offset = next_offset

    summaries.sort(key=lambda s: s.sort_key())
    logger.info(
        "table_extract list org=%s collection=%s scanned=%d tables=%d property_filter=%s",
        org_id,
        collection_name,
        scanned,
        len(summaries),
        bool(property_ids),
    )
    return summaries


def paginate_summaries(
    summaries: list[TableSummary],
    *,
    page: int,
    page_size: int,
) -> tuple[list[TableSummary], int]:
    if page_size not in ALLOWED_PAGE_SIZES:
        raise ValueError(f"page_size must be one of {ALLOWED_PAGE_SIZES}")
    if page < 1:
        raise ValueError("page must be >= 1")
    total = len(summaries)
    start = (page - 1) * page_size
    return summaries[start : start + page_size], total


def _load_table_payload_for_chunk(
    client: QdrantClient,
    collection_name: str,
    *,
    org_id: str,
    chunk_id: str,
) -> tuple[TableSummary, dict[str, Any]]:
    flt = _scroll_filter_for_org(org_id, chunk_id=chunk_id)
    offset = None
    payload: dict[str, Any] | None = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=flt,
            limit=SCROLL_BATCH_SIZE,
            offset=offset,
            with_payload=_DETAIL_PAYLOAD_KEYS,
            with_vectors=False,
        )
        if not points:
            break
        for point in points:
            point_payload = getattr(point, "payload", {}) or {}
            if str(point_payload.get("chunk_id") or "").strip() == chunk_id:
                payload = point_payload
                break
        if payload is not None or next_offset is None:
            break
        offset = next_offset

    if not payload:
        raise LookupError(f"table chunk not found: {chunk_id}")

    summary = _payload_to_summary(payload)
    if summary is None:
        raise LookupError(f"chunk is not a table or has no table_df: {chunk_id}")

    return summary, payload


def get_table_detail_for_chunk(
    client: QdrantClient,
    collection_name: str,
    *,
    org_id: str,
    chunk_id: str,
) -> tuple[TableSummary, str]:
    """Load one table chunk and return summary plus HTML for display."""
    summary, payload = _load_table_payload_for_chunk(
        client,
        collection_name,
        org_id=org_id,
        chunk_id=chunk_id,
    )
    table_html = normalize_table_html(str(payload.get("table_df") or ""))
    return summary, table_html


def get_table_xlsx_for_chunk(
    client: QdrantClient,
    collection_name: str,
    *,
    org_id: str,
    chunk_id: str,
) -> tuple[TableSummary, bytes]:
    """Load one table chunk and return summary plus .xlsx bytes with merged cells."""
    summary, payload = _load_table_payload_for_chunk(
        client,
        collection_name,
        org_id=org_id,
        chunk_id=chunk_id,
    )
    table_html = normalize_table_html(str(payload.get("table_df") or ""))
    xlsx_bytes = html_table_to_xlsx_bytes(table_html)
    return summary, xlsx_bytes
