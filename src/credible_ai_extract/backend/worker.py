from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote_plus

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from llama_cloud_services import LlamaParse
from llama_index.core import Document, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.google import GeminiEmbedding # Replace OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from credible_ai_extract.backend.document_types import DocumentType, get_document_type

load_dotenv()

logger = logging.getLogger(__name__)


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
    logging.basicConfig(
        level=os.getenv("CREDIBLE_WORKER_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    config = _load_config()
    session = _build_boto3_session(config)
    sqs_client = session.client("sqs", region_name=config.aws_region)
    s3_client = session.client("s3", region_name=config.aws_region)
    queue_url = _resolve_queue_url(sqs_client, config.queue_name)

    qdrant_client = _build_qdrant_client(config)
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=config.vector_db_collection,
    )
    embed_model = _build_gemini_embedding_model(config)

    logger.info(
        "Worker started: queue=%s collection=%s embedding_model=%s llama_parse=%s",
        config.queue_name,
        config.vector_db_collection,
        config.embedding_model,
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
            except (ClientError, KeyError, RuntimeError, ValueError) as e:
                logger.exception("Failed message %s: %s", message_id, e)
                # Leave message in queue for retry / DLQ handling.
            except Exception as e:  # pragma: no cover
                logger.exception("Unexpected error on message %s: %s", message_id, e)
                time.sleep(1)


def _load_config() -> WorkerConfig:
    """Read worker settings from environment with safe defaults."""
    return WorkerConfig(
        aws_region=(os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip() or None,
        aws_profile=os.getenv("AWS_PROFILE", "").strip() or None,
        queue_name=os.getenv("CREDIBLE_PDF_QUEUE_NAME", "").strip(),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-2.5-flash").strip(),
        vector_db_url=os.getenv("CREDIBLE_VECTORDB_URL", "http://localhost:6333").strip(),
        vector_db_collection=os.getenv("CREDIBLE_VECTORDB_COLLECTION", "credible_doc_chunks").strip(),
        llama_parse_result_type=os.getenv("CREDIBLE_LLAMA_PARSE_RESULT_TYPE", "markdown").strip(),
        max_number_of_messages=int(os.getenv("CREDIBLE_WORKER_BATCH_SIZE", "5")),
        wait_time_seconds=int(os.getenv("CREDIBLE_WORKER_WAIT_SECONDS", "20")),
        visibility_timeout_seconds=int(os.getenv("CREDIBLE_WORKER_VISIBILITY_TIMEOUT_SECONDS", "60")),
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
        raise RuntimeError("Missing CREDIBLE_PDF_QUEUE_NAME.")
    response = sqs_client.get_queue_url(QueueName=queue_name)
    return response["QueueUrl"]


def _build_qdrant_client(config: WorkerConfig) -> QdrantClient:
    """Create a Qdrant client from URL (and optional API key for Qdrant Cloud)."""
    url = config.vector_db_url.strip()
    if not url:
        raise RuntimeError("Missing CREDIBLE_VECTORDB_URL.")
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    kwargs: Dict[str, Any] = {"url": url}
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _build_openai_embedding_model(config: WorkerConfig) -> OpenAIEmbedding:
    """LlamaIndex OpenAI embedding wrapper (uses OPENAI_API_KEY from the environment)."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY for embeddings.")
    return OpenAIEmbedding(model=config.embedding_model, api_key=api_key)

def _build_gemini_embedding_model(config: WorkerConfig) -> GeminiEmbedding:
    """LlamaIndex Gemini embedding wrapper."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY for Gemini embeddings.")
    
    # Gemini 2.5 Flash is the LLM; for embeddings, we typically use 
    # 'models/text-embedding-004' which is optimized for this task.
    return GeminiEmbedding(
        model_name=config.embedding_model, 
        api_key=api_key
    )

def _require_llama_cloud_api_key() -> str:
    key = os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing LLAMA_CLOUD_API_KEY for LlamaParse.")
    return key


def _pdf_bytes_to_markdown_documents(
    pdf_bytes: bytes,
    *,
    doc_type: DocumentType,
    result_type: str,
) -> List[Document]:
    """Use LlamaParse (cloud) to turn a PDF into markdown-backed LlamaIndex Documents."""
    api_key = _require_llama_cloud_api_key()
    parser = LlamaParse(result_type=result_type, api_key=api_key)
    file_extractor: Dict[str, LlamaParse] = {".pdf": parser}

    parser.load_data(pdf_bytes, extra_info={"document_type": doc_type.chunk_size})

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        documents = SimpleDirectoryReader(
            input_files=[tmp_path],
            file_extractor=file_extractor,
        ).load_data()
        return documents
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _document_type_from_key_or_metadata(s3_key: str, metadata: Dict[str, str]) -> str:
    """Pick document type from S3 metadata first, then infer from object key path."""
    document_type = (metadata.get("document-type") or "").strip()
    if document_type:
        return document_type
    parts = Path(s3_key).parts
    # uploads/<document_type>/<uuid>.pdf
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


def _ingest_markdown_documents_to_qdrant(
    documents: List[Document],
    *,
    doc_type: DocumentType,
    bucket: str,
    key: str,
    object_id: str,
    embed_model: GeminiEmbedding,
    vector_store: QdrantVectorStore,
) -> int:
    """Chunk markdown documents by document type, embed with LlamaIndex, upsert via QdrantClient."""
    splitter = SentenceSplitter(
        chunk_size=doc_type.chunk_size,
        chunk_overlap=doc_type.chunk_overlap,
    )
    for doc in documents:
        doc.metadata.setdefault("bucket", bucket)
        doc.metadata.setdefault("key", key)
        doc.metadata.setdefault("document_type", doc_type.key)
        doc.metadata.setdefault("object_id", object_id)

    nodes = splitter.get_nodes_from_documents(documents)
    for idx, node in enumerate(nodes):
        node.metadata.setdefault("chunk_index", idx)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=False,
    )
    return len(nodes)


def _process_single_s3_object(
    s3_client: Any,
    config: WorkerConfig,
    embed_model: GeminiEmbedding,
    vector_store: QdrantVectorStore,
    bucket: str,
    key: str,
) -> None:
    """Fetch one S3 PDF, parse to markdown with LlamaParse, chunk/embed/upsert with LlamaIndex + Qdrant."""
    response = s3_client.get_object(Bucket=bucket, Key=key)
    metadata = response.get("Metadata") or {}
    raw_bytes = response["Body"].read()
    doc_type_key = _document_type_from_key_or_metadata(key, metadata)
    doc_type: DocumentType = get_document_type(doc_type_key)

    documents = _pdf_bytes_to_markdown_documents(
        raw_bytes,
        result_type=config.llama_parse_result_type,
        doc_type=doc_type,
    )
    if not documents:
        logger.warning("LlamaParse returned no documents for '%s/%s'; skipping.", bucket, key)
        return

    object_id = f"s3://{bucket}/{key}"
    n = _ingest_markdown_documents_to_qdrant(
        documents,
        doc_type=doc_type,
        bucket=bucket,
        key=key,
        object_id=object_id,
        embed_model=embed_model,
        vector_store=vector_store,
    )
    logger.info("Stored %s chunks for '%s'.", n, object_id)

if __name__ == "__main__":
    run_worker()
