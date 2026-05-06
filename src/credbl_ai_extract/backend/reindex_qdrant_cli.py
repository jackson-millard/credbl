"""
Manual Qdrant reindex after chunking / embedding-affecting code changes.

Deletes existing vectors for each target upload (org_id + object_id), then
re-ingests from S3 using the same pipeline as the SQS worker.

Use this when rolling out citation metadata changes (for example source file/page
references) so previously ingested chunks pick up the new payload fields.

Requires optional ``[worker]`` dependencies, DB URL, S3, Qdrant, Gemini, LlamaParse.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import uuid
from typing import Sequence

import boto3
from dotenv import load_dotenv
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from qdrant_client import QdrantClient
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from credbl_ai_extract.backend.db.models import TenantUpload
from credbl_ai_extract.backend.db.session import database_url_async
from credbl_ai_extract.backend.qdrant_document_chunks import (
    delete_chunks_for_s3_object,
    ensure_ingestion_payload_indexes,
)
from credbl_ai_extract.backend.qdrant_vector_store_factory import (
    build_qdrant_vector_store,
    ensure_hybrid_qdrant_collection,
    qdrant_hybrid_enabled,
)
from credbl_ai_extract.backend.s3_object_ingest import IngestionTerminalFailure, process_s3_object_for_qdrant
from credbl_ai_extract.backend.utils import aws_region_from_env, s3_bucket_from_env
from credbl_ai_extract.backend.worker_config import WorkerConfig, load_worker_config
from credbl_ai_extract.logging_config import configure_credbl_logging

logger = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Delete Qdrant chunks for selected uploads (by Postgres row), then re-ingest PDFs from S3. "
            "Run only after deploying chunk/metadata changes that require a rebuild."
        )
    )
    p.add_argument(
        "--upload-id",
        action="append",
        default=[],
        metavar="UUID",
        help="Restrict to one or more upload row UUIDs (repeat flag).",
    )
    p.add_argument("--org-id", default="", help="Restrict targets to this org_id.")
    p.add_argument(
        "--all-completed",
        action="store_true",
        help="Select all uploads with ingestion_status=completed (dangerous in prod).",
    )
    p.add_argument(
        "--i-understand",
        action="store_true",
        help="Required with --all-completed to confirm you intend a broad reindex.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching uploads without calling Qdrant or S3 ingest.",
    )
    return p.parse_args(argv)


def _build_boto3_session(config: WorkerConfig) -> boto3.Session:
    kwargs: dict[str, object] = {}
    region = config.aws_region or aws_region_from_env()
    if region:
        kwargs["region_name"] = region
    if config.aws_profile:
        kwargs["profile_name"] = config.aws_profile
    return boto3.Session(**kwargs)


def _build_qdrant_client(config: WorkerConfig) -> QdrantClient:
    url = config.vector_db_url.strip()
    if not url:
        raise RuntimeError("Missing CREDBL_VECTORDB_URL.")
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    kwargs: dict[str, object] = {"url": url}
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _build_gemini_embedding_model(config: WorkerConfig) -> GoogleGenAIEmbedding:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY for Gemini embeddings.")
    return GoogleGenAIEmbedding(model_name=config.embedding_model, api_key=api_key)


async def _load_targets(session: AsyncSession, args: argparse.Namespace) -> list[TenantUpload]:
    conditions = []
    if args.org_id.strip():
        conditions.append(TenantUpload.org_id == args.org_id.strip())
    if args.upload_id:
        uuids = []
        for raw in args.upload_id:
            try:
                uuids.append(uuid.UUID(raw.strip()))
            except ValueError as exc:
                raise SystemExit(f"Invalid --upload-id UUID: {raw!r}") from exc
        conditions.append(TenantUpload.id.in_(uuids))
    if args.all_completed:
        conditions.append(TenantUpload.ingestion_status == "completed")

    stmt = select(TenantUpload).where(and_(*conditions)).order_by(TenantUpload.created_at)
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def _async_main(args: argparse.Namespace) -> int:
    engine = create_async_engine(database_url_async(), pool_pre_ping=True)
    try:
        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with factory() as session:
            rows = await _load_targets(session, args)
    finally:
        await engine.dispose()

    if not rows:
        logger.warning("No uploads matched the criteria.")
        return 0

    bucket = s3_bucket_from_env()
    config = load_worker_config()
    session_boto = _build_boto3_session(config)
    s3_client = session_boto.client("s3", region_name=config.aws_region or aws_region_from_env())
    qdrant = _build_qdrant_client(config)
    if qdrant_hybrid_enabled():
        ensure_hybrid_qdrant_collection(qdrant, config.vector_db_collection)
    ensure_ingestion_payload_indexes(qdrant, config.vector_db_collection)
    vector_store = build_qdrant_vector_store(qdrant, config.vector_db_collection)
    embed_model = _build_gemini_embedding_model(config)

    for row in rows:
        key = row.s3_key
        org_id = row.org_id
        object_id = f"s3://{bucket}/{key}"
        logger.info(
            "Reindex upload_id=%s org_id=%s object_id=%s dry_run=%s",
            row.id,
            org_id,
            object_id,
            args.dry_run,
        )
        if args.dry_run:
            continue
        delete_chunks_for_s3_object(
            qdrant,
            config.vector_db_collection,
            org_id=org_id,
            object_id=object_id,
        )
        try:
            process_s3_object_for_qdrant(
                s3_client=s3_client,
                config=config,
                embed_model=embed_model,
                vector_store=vector_store,
                bucket=bucket,
                key=key,
            )
        except IngestionTerminalFailure:
            logger.error("Ingestion failed for upload_id=%s object_id=%s", row.id, object_id)
            return 1

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = _parse_args(argv)

    if args.org_id.strip() and not args.upload_id and not args.all_completed:
        print(
            "--org-id must be used with --upload-id and/or --all-completed (refusing whole-org default).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if args.all_completed and not args.i_understand:
        print(
            "Refusing --all-completed without --i-understand (broad reindex). "
            "Pass --i-understand after verifying org/env/collection.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if not args.upload_id and not args.all_completed:
        print(
            "Provide --upload-id (one or more) and/or --all-completed to select targets.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    configure_credbl_logging(worker_module=True)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    sys.exit(main())
