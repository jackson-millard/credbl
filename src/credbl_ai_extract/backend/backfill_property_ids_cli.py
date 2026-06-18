"""
Backfill stable upload-time property_id values and optionally patch Qdrant payloads.

Does not re-embed vectors. Use credbl-reindex-qdrant for full re-ingest when needed.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from typing import Sequence

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from credbl_ai_extract.backend.db.session import database_url_async
from credbl_ai_extract.backend.metadata_ingestion import property_id_from_normalized_address
from credbl_ai_extract.backend.qdrant_document_chunks import qdrant_client_from_env
from credbl_ai_extract.logging_config import configure_credbl_logging

logger = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Backfill uploads.property_id from normalized addresses and optionally "
            "patch Qdrant chunk payloads (property_id only, no re-embedding)."
        )
    )
    p.add_argument("--org-id", default="", help="Restrict to one org_id.")
    p.add_argument(
        "--uploads-only",
        action="store_true",
        help="Update Postgres uploads rows missing property_id (default if no flags).",
    )
    p.add_argument(
        "--qdrant-payload",
        action="store_true",
        help="Patch property_id on existing Qdrant points from upload rows (no re-embed).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without writing.",
    )
    return p.parse_args(argv)


async def _backfill_uploads(*, org_id: str, dry_run: bool) -> int:
    engine = create_async_engine(database_url_async(), pool_pre_ping=True)
    updated = 0
    try:
        async with engine.begin() as conn:
            params: dict[str, str] = {}
            org_filter = ""
            if org_id.strip():
                org_filter = "AND org_id = :org_id"
                params["org_id"] = org_id.strip()
            result = await conn.execute(
                text(
                    "SELECT id, org_id, property_address, property_id FROM uploads "
                    "WHERE property_address IS NOT NULL AND trim(property_address) <> '' "
                    f"AND (property_id IS NULL OR trim(property_id) = '') {org_filter}"
                ),
                params,
            )
            rows = result.all()
            for row in rows:
                uid, row_org, address, _ = row[0], row[1], row[2], row[3]
                pid = property_id_from_normalized_address(str(row_org), str(address))
                logger.info(
                    "upload property_id backfill upload_id=%s org=%s property_id=%s",
                    uid,
                    row_org,
                    pid,
                )
                if not dry_run:
                    await conn.execute(
                        text("UPDATE uploads SET property_id = :pid WHERE id = :id"),
                        {"pid": pid, "id": uid},
                    )
                updated += 1
    finally:
        await engine.dispose()
    return updated


def _object_id_to_s3_key(object_id: str) -> str | None:
    prefix = "s3://"
    if not object_id.startswith(prefix):
        return None
    rest = object_id[len(prefix) :]
    slash = rest.find("/")
    if slash == -1:
        return None
    return rest[slash + 1 :]


async def _load_upload_property_map(*, org_id: str) -> dict[str, str]:
    engine = create_async_engine(database_url_async(), pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            params: dict[str, str] = {}
            org_filter = ""
            if org_id.strip():
                org_filter = "AND org_id = :org_id"
                params["org_id"] = org_id.strip()
            result = await conn.execute(
                text(
                    "SELECT s3_key, property_id FROM uploads "
                    "WHERE property_id IS NOT NULL AND trim(property_id) <> '' "
                    f"{org_filter}"
                ),
                params,
            )
            out: dict[str, str] = {}
            for row in result.all():
                key = str(row[0]).strip()
                pid = str(row[1]).strip()
                if key and pid:
                    out[key] = pid
            return out
    finally:
        await engine.dispose()


def _backfill_qdrant_payloads(*, org_id: str, dry_run: bool) -> int:
    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise RuntimeError("Missing CREDBL_VECTORDB_COLLECTION.")

    key_to_pid = asyncio.run(_load_upload_property_map(org_id=org_id))
    if not key_to_pid:
        logger.warning("No uploads with property_id found; skipping Qdrant patch.")
        return 0

    client: QdrantClient = qdrant_client_from_env()
    must: list[qdrant_models.Condition] = []
    if org_id.strip():
        must.append(
            qdrant_models.FieldCondition(
                key="org_id",
                match=qdrant_models.MatchValue(value=org_id.strip()),
            )
        )
    flt = qdrant_models.Filter(must=must) if must else None

    patched = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=flt,
            limit=256,
            offset=offset,
            with_payload=["object_id", "property_id", "org_id"],
            with_vectors=False,
        )
        if not points:
            break
        for point in points:
            payload = point.payload or {}
            object_id = str(payload.get("object_id") or "").strip()
            s3_key = _object_id_to_s3_key(object_id)
            if not s3_key:
                continue
            expected = key_to_pid.get(s3_key)
            if not expected:
                continue
            current = str(payload.get("property_id") or "").strip()
            if current == expected:
                continue
            logger.info(
                "qdrant property_id patch point=%s object_id=%s property_id=%s",
                point.id,
                object_id,
                expected,
            )
            if not dry_run:
                client.set_payload(
                    collection_name=collection,
                    points=[point.id],
                    payload={"property_id": expected},
                )
            patched += 1
        if offset is None:
            break
    return patched


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    configure_credbl_logging()
    args = _parse_args(argv)
    uploads_only = args.uploads_only or not args.qdrant_payload

    upload_count = 0
    qdrant_count = 0
    if uploads_only:
        upload_count = asyncio.run(
            _backfill_uploads(org_id=args.org_id, dry_run=args.dry_run)
        )
        logger.info("upload property_id backfill rows=%d dry_run=%s", upload_count, args.dry_run)
    if args.qdrant_payload:
        qdrant_count = _backfill_qdrant_payloads(org_id=args.org_id, dry_run=args.dry_run)
        logger.info("qdrant property_id patch points=%d dry_run=%s", qdrant_count, args.dry_run)

    if args.dry_run:
        print(f"dry-run uploads={upload_count} qdrant_points={qdrant_count}")
    else:
        print(f"updated uploads={upload_count} qdrant_points={qdrant_count}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception("backfill_property_ids failed")
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
