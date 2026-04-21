from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote_plus

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from credbl_ai_extract.backend.document_types import DocumentType, get_document_type
from credbl_ai_extract.backend.db.worker_upload_status import update_upload_ingestion_sync
from credbl_ai_extract.backend.gemini_retry import _is_rate_limit_error
from credbl_ai_extract.backend.metadata_ingestion import (
    normalized_document_metadata_from_upload,
    parse_upload_metadata_from_s3_metadata,
)
from credbl_ai_extract.backend.workerFunctions.pdf_to_markdown import pdf_bytes_to_markdown_documents
from credbl_ai_extract.backend.workerFunctions.markdown_ingester import ingest_markdown_documents_to_qdrant
from credbl_ai_extract.logging_config import configure_credbl_logging

load_dotenv()

logger = logging.getLogger(__name__)


class IngestionTerminalFailure(Exception):
    """Handled ingestion failure: Postgres row updated; SQS message should be deleted."""


def _classify_ingestion_exception(exc: BaseException) -> tuple[str, str]:
    if _is_rate_limit_error(exc):
        return (
            "rate_limited",
            "The AI service is temporarily limiting requests. Please try again in a few minutes.",
        )
    if isinstance(exc, RuntimeError):
        return ("parse_error", str(exc)[:4000])
    if isinstance(exc, ValueError):
        return ("parse_error", str(exc)[:4000])
    return ("unknown", str(exc)[:4000])


def _persist_ingestion_failure(
    *,
    upload_id: Optional[uuid.UUID],
    org_id: str,
    content_sha256: Optional[str],
    error_code: str,
    message: str,
) -> None:
    try:
        update_upload_ingestion_sync(
            upload_id=upload_id,
            org_id=org_id,
            content_sha256=content_sha256,
            ingestion_status="failed",
            ingestion_error=message,
            ingestion_error_code=error_code,
        )
    except Exception:
        logger.exception(
            "Failed to persist ingestion failure upload_id=%s org=%s",
            upload_id,
            org_id,
        )


@dataclass(frozen=True)
class WorkerConfig:
    """Runtime configuration loaded from environment variables."""

    aws_region: Optional[str]
    aws_profile: Optional[str]
    queue_name: str
    embedding_model: str
    vector_db_url: str
    vector_db_collection: str
    llama_parse_result_type: str
    max_number_of_messages: int
    wait_time_seconds: int
    visibility_timeout_seconds: int


def run_worker() -> None:
    """Continuously poll SQS, process each S3 event, and ack successful messages."""
    configure_credbl_logging(worker_module=True)

    config = _load_config()
    logger.info(
        "Worker config loaded: queue=%s region=%s collection=%s embedding_model=%s llama_parse=%s",
        config.queue_name or "(missing)",
        config.aws_region or "(default)",
        config.vector_db_collection,
        config.embedding_model,
        config.llama_parse_result_type,
    )

    session = _build_boto3_session(config)
    sqs_client = session.client("sqs", region_name=config.aws_region)
    s3_client = session.client("s3", region_name=config.aws_region)
    queue_url = _resolve_queue_url(sqs_client, config.queue_name)
    logger.info("Resolved SQS queue URL for queue=%s", config.queue_name)

    logger.info("Initializing Qdrant client for %s", config.vector_db_url)
    qdrant_client = _build_qdrant_client(config)
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=config.vector_db_collection,
    )
    logger.info("Initializing Gemini embedding model %s", config.embedding_model)
    embed_model = _build_gemini_embedding_model(config)

    logger.info(
        "Worker ready: polling queue=%s collection=%s llama_parse=%s",
        config.queue_name,
        config.vector_db_collection,
        config.llama_parse_result_type,
    )

    while True:
        response = sqs_client.receive_message(
            QueueUrl=queue_url,
            MaxNumberOfMessages=max(1, min(config.max_number_of_messages, 10)),
            WaitTimeSeconds=max(0, min(config.wait_time_seconds, 20)),
            VisibilityTimeout=max(0, config.visibility_timeout_seconds),
        )

        messages = response.get("Messages", [])
        if not messages:
            continue

        for message in messages:
            receipt_handle = message["ReceiptHandle"]
            message_id = message.get("MessageId", "unknown")

            try:
                s3_events = _parse_s3_events(message["Body"])
                for bucket, key in s3_events:
                    _process_single_s3_object(
                        s3_client=s3_client,
                        config=config,
                        embed_model=embed_model,
                        vector_store=vector_store,
                        bucket=bucket,
                        key=key,
                    )
                sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
            except IngestionTerminalFailure:
                logger.info(
                    "Terminal ingestion failure for message %s; deleting SQS message.",
                    message_id,
                )
                sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
            except (ClientError, KeyError, ValueError) as e:
                logger.exception("Failed message %s: %s", message_id, e)
            except Exception as e:  # pragma: no cover
                logger.exception("Unexpected error on message %s: %s", message_id, e)
                time.sleep(1)


def _load_config() -> WorkerConfig:
    """Read worker settings from environment with safe defaults."""
    return WorkerConfig(
        aws_region=(os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip() or None,
        aws_profile=os.getenv("AWS_PROFILE", "").strip() or None,
        queue_name=os.getenv("CREDBL_PDF_QUEUE_NAME", "").strip(),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-2.5-flash").strip(),
        vector_db_url=os.getenv("CREDBL_VECTORDB_URL", "http://localhost:6333").strip(),
        vector_db_collection=os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip(),
        llama_parse_result_type=os.getenv("CREDBL_LLAMA_PARSE_RESULT_TYPE", "markdown").strip(),
        max_number_of_messages=int(os.getenv("CREDBL_WORKER_BATCH_SIZE", "5")),
        wait_time_seconds=int(os.getenv("CREDBL_WORKER_WAIT_SECONDS", "20")),
        visibility_timeout_seconds=int(os.getenv("CREDBL_WORKER_VISIBILITY_TIMEOUT_SECONDS", "600")),
    )


def _build_boto3_session(config: WorkerConfig) -> boto3.Session:
    """Build a boto3 session honoring optional region/profile overrides."""
    kwargs: Dict[str, Any] = {}
    if config.aws_region:
        kwargs["region_name"] = config.aws_region
    if config.aws_profile:
        kwargs["profile_name"] = config.aws_profile
    return boto3.Session(**kwargs)


def _resolve_queue_url(sqs_client: Any, queue_name: str) -> str:
    """Resolve queue URL from queue name for receive/delete operations."""
    if not queue_name:
        raise RuntimeError("Missing CREDBL_PDF_QUEUE_NAME.")
    response = sqs_client.get_queue_url(QueueName=queue_name)
    return response["QueueUrl"]


def _build_qdrant_client(config: WorkerConfig) -> QdrantClient:
    """Create a Qdrant client from URL (and optional API key for Qdrant Cloud)."""
    url = config.vector_db_url.strip()
    if not url:
        raise RuntimeError("Missing CREDBL_VECTORDB_URL.")
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    kwargs: Dict[str, Any] = {"url": url}
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _build_gemini_embedding_model(config: WorkerConfig) -> GoogleGenAIEmbedding:
    """Google GenAI embeddings (requires ``llama-index-embeddings-google-genai``)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY for Gemini embeddings.")
    return GoogleGenAIEmbedding(model_name=config.embedding_model, api_key=api_key)


def _document_type_from_key_or_metadata(s3_key: str, metadata: Dict[str, str]) -> str:
    """Pick document type from S3 metadata first, then infer from object key path."""
    document_type = (metadata.get("document-type") or "").strip()
    if document_type:
        return document_type
    parts = Path(s3_key).parts
    if len(parts) >= 2:
        return parts[-2]
    raise RuntimeError(f"Unable to determine document type for key '{s3_key}'.")


def _parse_s3_events(message_body: str) -> List[Tuple[str, str]]:
    """Parse SQS message body and return (bucket, key) pairs for S3 records."""
    payload = json.loads(message_body)
    records = payload.get("Records", [])
    items: List[Tuple[str, str]] = []
    for record in records:
        if record.get("eventSource") != "aws:s3":
            continue
        bucket = record["s3"]["bucket"]["name"]
        key = unquote_plus(record["s3"]["object"]["key"])
        items.append((bucket, key))
    return items


def _parse_upload_uuid(metadata: Dict[str, str]) -> Optional[uuid.UUID]:
    raw = (metadata.get("upload-id") or "").strip()
    if not raw:
        return None
    try:
        return uuid.UUID(raw)
    except ValueError:
        logger.warning("Invalid upload-id in S3 metadata: %s", raw[:80])
        return None


def _process_single_s3_object(
    s3_client: Any,
    config: WorkerConfig,
    embed_model: GoogleGenAIEmbedding,
    vector_store: QdrantVectorStore,
    bucket: str,
    key: str,
) -> None:
    """Fetch one S3 PDF, parse to markdown with LlamaParse, chunk/embed/upsert with LlamaIndex + Qdrant."""
    response = s3_client.get_object(Bucket=bucket, Key=key)
    metadata = {k.lower(): v for k, v in (response.get("Metadata") or {}).items()}
    raw_bytes = response["Body"].read()
    upload_uuid = _parse_upload_uuid(metadata)
    content_sha256 = (metadata.get("content-sha256") or "").strip() or None
    org_id = (metadata.get("org-id") or "").strip()

    if upload_uuid is None and not content_sha256:
        logger.warning(
            "Missing upload-id and content-sha256 in S3 metadata for s3://%s/%s; "
            "ingestion status will not be updated in Postgres.",
            bucket,
            key,
        )

    try:
        doc_type_key = _document_type_from_key_or_metadata(key, metadata)
        doc_type: DocumentType = get_document_type(doc_type_key)
        upload_metadata = parse_upload_metadata_from_s3_metadata(metadata)

        if not org_id:
            raise RuntimeError(
                f"Missing org-id in S3 metadata for s3://{bucket}/{key} (required for Qdrant scope)."
            )

        documents = pdf_bytes_to_markdown_documents(
            raw_bytes,
            result_type=config.llama_parse_result_type,
            doc_type=doc_type,
        )

        logger.debug("LlamaParse documents detail: %s", documents)
        logger.info(
            "LlamaParse produced %s document(s) for s3://%s/%s",
            len(documents),
            bucket,
            key,
        )
        if not documents:
            logger.warning("LlamaParse returned no documents for '%s/%s'.", bucket, key)
            _persist_ingestion_failure(
                upload_id=upload_uuid,
                org_id=org_id,
                content_sha256=content_sha256,
                error_code="parse_error",
                message="No document pages were extracted from this PDF.",
            )
            raise IngestionTerminalFailure()

        normalized_metadata = normalized_document_metadata_from_upload(
            upload_metadata,
            source_file=key,
        )

        object_id = f"s3://{bucket}/{key}"
        n = ingest_markdown_documents_to_qdrant(
            documents,
            doc_type=doc_type,
            bucket=bucket,
            key=key,
            object_id=object_id,
            document_metadata=normalized_metadata,
            org_id=org_id,
            embed_model=embed_model,
            vector_store=vector_store,
        )
        logger.info("Stored %s chunks for '%s'.", n, object_id)

        update_upload_ingestion_sync(
            upload_id=upload_uuid,
            org_id=org_id,
            content_sha256=content_sha256,
            ingestion_status="completed",
            ingestion_error=None,
            ingestion_error_code=None,
        )
    except IngestionTerminalFailure:
        raise
    except Exception as e:
        code, msg = _classify_ingestion_exception(e)
        can_persist = bool(org_id and (upload_uuid is not None or content_sha256))
        if can_persist:
            _persist_ingestion_failure(
                upload_id=upload_uuid,
                org_id=org_id,
                content_sha256=content_sha256,
                error_code=code,
                message=msg,
            )
            raise IngestionTerminalFailure() from e
        raise


if __name__ == "__main__":
    run_worker()
