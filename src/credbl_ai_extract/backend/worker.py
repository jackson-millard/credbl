from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Tuple
from urllib.parse import unquote_plus

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from qdrant_client import QdrantClient

from credbl_ai_extract.backend.qdrant_document_chunks import ensure_ingestion_payload_indexes
from credbl_ai_extract.backend.qdrant_vector_store_factory import (
    build_qdrant_vector_store,
    ensure_hybrid_qdrant_collection,
    qdrant_hybrid_enabled,
)
from credbl_ai_extract.backend.s3_object_ingest import IngestionTerminalFailure, process_s3_object_for_qdrant
from credbl_ai_extract.backend.worker_config import WorkerConfig, load_worker_config
from credbl_ai_extract.logging_config import configure_credbl_logging

load_dotenv()

logger = logging.getLogger(__name__)


def run_worker() -> None:
    """Continuously poll SQS, process each S3 event, and ack successful messages."""
    configure_credbl_logging(worker_module=True)

    config = load_worker_config()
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
    if qdrant_hybrid_enabled():
        ensure_hybrid_qdrant_collection(qdrant_client, config.vector_db_collection)
        ensure_ingestion_payload_indexes(qdrant_client, config.vector_db_collection)
    vector_store = build_qdrant_vector_store(
        qdrant_client,
        config.vector_db_collection,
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
                    process_s3_object_for_qdrant(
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


if __name__ == "__main__":
    run_worker()
