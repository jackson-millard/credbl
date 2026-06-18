"""S3 documents (PDF, Word, spreadsheets) → LlamaParse → Qdrant ingestion (shared by SQS worker and manual reindex CLI)."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar

from llama_index.core import Document
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

from credbl_ai_extract.backend.document_types import DocumentType, get_document_type
from credbl_ai_extract.backend.db.worker_upload_status import update_upload_ingestion_sync
from credbl_ai_extract.backend.gemini_retry import _is_rate_limit_error
from credbl_ai_extract.backend.db.upload_file_lookup import (
    fetch_upload_file_name_sync,
    fetch_upload_property_id_sync,
)
from credbl_ai_extract.backend.metadata_ingestion import (
    normalized_document_metadata_for_ingest,
    parse_upload_metadata_from_s3_metadata,
)
from credbl_ai_extract.backend.qdrant_document_chunks import delete_chunks_for_s3_object, qdrant_client_from_env
from credbl_ai_extract.backend.qdrant_vector_store_factory import (
    assert_qdrant_hybrid_collection_ready,
    qdrant_hybrid_enabled,
)
from credbl_ai_extract.backend.worker_config import WorkerConfig
from credbl_ai_extract.backend.workerFunctions.csv_to_markdown import csv_bytes_to_markdown_documents
from credbl_ai_extract.backend.workerFunctions.markdown_ingester import ingest_markdown_documents_to_qdrant
from credbl_ai_extract.backend.workerFunctions.pdf_to_markdown import pdf_bytes_to_markdown_documents
from credbl_ai_extract.backend.workerFunctions.word_to_markdown import word_bytes_to_markdown_documents

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _call_with_retry(
    fn: Callable[[], _T],
    *,
    attempts: int = 6,
    delay_seconds: float = 1.0,
    is_success: Callable[[_T], bool] | None = None,
) -> _T:
    """Retry a sync DB helper when the upload row may not be visible yet."""
    last: _T | None = None
    for attempt in range(attempts):
        last = fn()
        if is_success is None or is_success(last):
            return last
        if attempt + 1 < attempts:
            time.sleep(delay_seconds)
    assert last is not None
    return last


class IngestionTerminalFailure(Exception):
    """Handled ingestion failure: Postgres row updated; SQS message should be deleted."""


def _document_type_from_key_or_metadata(s3_key: str, metadata: Dict[str, str]) -> str:
    """Pick document type from S3 metadata first, then infer from object key path."""
    document_type = (metadata.get("document-type") or "").strip()
    if document_type:
        return document_type
    parts = Path(s3_key).parts
    if len(parts) >= 2:
        return parts[-2]
    raise RuntimeError(f"Unable to determine document type for key '{s3_key}'.")


def _parse_upload_uuid(metadata: Dict[str, str]) -> Optional[uuid.UUID]:
    raw = (metadata.get("upload-id") or "").strip()
    if not raw:
        return None
    try:
        return uuid.UUID(raw)
    except ValueError:
        logger.warning("Invalid upload-id in S3 metadata: %s", raw[:80])
        return None


def _classify_ingestion_exception(exc: BaseException) -> tuple[str, str]:
    msg = str(exc)
    if "Not existing vector name" in msg or "Qdrant hybrid collection schema mismatch" in msg:
        return (
            "qdrant_vector_schema_mismatch",
            (
                "Qdrant vector schema mismatch. The collection does not expose the expected "
                "vector names for current hybrid settings. Recreate/reindex the collection or "
                "set CREDBL_QDRANT_HYBRID=0 for legacy dense-only mode."
            ),
        )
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
        updated = update_upload_ingestion_sync(
            upload_id=upload_id,
            org_id=org_id,
            content_sha256=content_sha256,
            ingestion_status="failed",
            ingestion_error=message,
            ingestion_error_code=error_code,
        )
        logger.info(
            "ingestion_status_transition pending_to_failed org=%s upload_id=%s updated=%s error_code=%s",
            org_id,
            upload_id,
            updated,
            error_code,
        )
    except Exception:
        logger.exception(
            "Failed to persist ingestion failure upload_id=%s org=%s",
            upload_id,
            org_id,
        )


def _cleanup_partial_vectors(*, config: WorkerConfig, org_id: str, bucket: str, key: str) -> None:
    object_id = f"s3://{bucket}/{key}"
    logger.warning(
        "Attempting vector cleanup after ingestion failure org=%s object_id=%s",
        org_id,
        object_id,
    )
    qdrant = qdrant_client_from_env()
    delete_chunks_for_s3_object(
        qdrant,
        config.vector_db_collection,
        org_id=org_id,
        object_id=object_id,
    )
    logger.info(
        "Vector cleanup after ingestion failure succeeded org=%s object_id=%s",
        org_id,
        object_id,
    )


def _ingest_original_filename(s3_key: str, metadata: Dict[str, str]) -> str:
    """Filename for parse MIME/extension; prefer S3 user metadata when it matches the object suffix."""
    suffix = Path(s3_key).suffix.lower()
    display = (metadata.get("file-name") or "").strip()
    key_base = Path(s3_key).name
    if suffix in (".pdf", ".doc", ".docx", ".csv") and display.lower().endswith(suffix):
        return display
    return key_base


def _bytes_to_markdown_documents(
    *,
    raw_bytes: bytes,
    s3_key: str,
    metadata: Dict[str, str],
    doc_type: DocumentType,
    result_type: str,
) -> list[Document]:
    suffix = Path(s3_key).suffix.lower()
    if suffix == ".pdf":
        return pdf_bytes_to_markdown_documents(
            raw_bytes,
            result_type=result_type,
            doc_type=doc_type,
        )
    if suffix in (".doc", ".docx"):
        return word_bytes_to_markdown_documents(
            raw_bytes,
            original_filename=_ingest_original_filename(s3_key, metadata),
            result_type=result_type,
            doc_type=doc_type,
        )
    if suffix == ".csv":
        return csv_bytes_to_markdown_documents(
            raw_bytes,
            original_filename=_ingest_original_filename(s3_key, metadata),
            result_type=result_type,
            doc_type=doc_type,
        )
    raise RuntimeError(
        f"Unsupported document extension {suffix!r} for key {s3_key!r}; "
        "expected .pdf, .doc, .docx, or .csv."
    )


def _resolve_property_id_for_ingest(
    *,
    metadata: Dict[str, str],
    org_id: str,
    upload_uuid: Optional[uuid.UUID],
    content_sha256: Optional[str],
    s3_key: str,
) -> Optional[str]:
    from_s3 = (metadata.get("property-id") or "").strip()
    if from_s3:
        return from_s3
    return fetch_upload_property_id_sync(
        org_id=org_id,
        upload_id=upload_uuid,
        content_sha256=content_sha256,
        s3_key=s3_key,
    )


def process_s3_object_for_qdrant(
    s3_client: Any,
    config: WorkerConfig,
    embed_model: GoogleGenAIEmbedding,
    vector_store: QdrantVectorStore,
    bucket: str,
    key: str,
) -> None:
    """Fetch one S3 object (PDF, Word, or spreadsheet), parse to markdown with LlamaParse, chunk/embed/upsert."""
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

    upsert_attempted = False
    upsert_completed = False
    object_id = f"s3://{bucket}/{key}"
    try:
        doc_type_key = _document_type_from_key_or_metadata(key, metadata)
        doc_type: DocumentType = get_document_type(doc_type_key)
        upload_metadata = parse_upload_metadata_from_s3_metadata(metadata)

        if not org_id:
            raise RuntimeError(
                f"Missing org-id in S3 metadata for s3://{bucket}/{key} (required for Qdrant scope)."
            )

        if qdrant_hybrid_enabled():
            assert_qdrant_hybrid_collection_ready(
                qdrant_client_from_env(),
                config.vector_db_collection,
            )

        documents = _bytes_to_markdown_documents(
            raw_bytes=raw_bytes,
            s3_key=key,
            metadata=metadata,
            doc_type=doc_type,
            result_type=config.llama_parse_result_type,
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
                message="No document content was extracted from this file after parsing.",
            )
            raise IngestionTerminalFailure()

        upload_display_name = (upload_metadata.upload_file_name or "").strip() or None
        if not upload_display_name:
            upload_display_name = fetch_upload_file_name_sync(org_id=org_id, s3_key=key)

        property_id = _resolve_property_id_for_ingest(
            metadata=metadata,
            org_id=org_id,
            upload_uuid=upload_uuid,
            content_sha256=content_sha256,
            s3_key=key,
        )
        normalized_metadata = normalized_document_metadata_for_ingest(
            upload_metadata,
            org_id=org_id,
            property_id=property_id,
            source_file=key,
            upload_file_name=upload_display_name,
        )

        upsert_attempted = True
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
        upsert_completed = True
        logger.info("Stored %s chunks for '%s'.", n, object_id)

        try:
            updated = _call_with_retry(
                lambda: update_upload_ingestion_sync(
                    upload_id=upload_uuid,
                    org_id=org_id,
                    content_sha256=content_sha256,
                    ingestion_status="completed",
                    ingestion_error=None,
                    ingestion_error_code=None,
                ),
                is_success=bool,
            )
            if not updated:
                raise RuntimeError(
                    f"Upload row not found for completed ingestion upload_id={upload_uuid} org={org_id}"
                )
            logger.info(
                "ingestion_status_transition pending_to_completed org=%s upload_id=%s updated=%s chunks=%s",
                org_id,
                upload_uuid,
                updated,
                n,
            )
        except Exception:
            # Keep vectors and preserve completed ingest semantics; do not backfill as failed.
            logger.exception(
                "ingestion_status_transition pending_to_completed_failed org=%s upload_id=%s object_id=%s "
                "chunks=%s",
                org_id,
                upload_uuid,
                object_id,
                n,
            )
            raise IngestionTerminalFailure()
    except IngestionTerminalFailure:
        raise
    except Exception as e:
        code, msg = _classify_ingestion_exception(e)
        if upsert_completed:
            logger.warning(
                "ingestion_post_upsert_exception org=%s upload_id=%s object_id=%s code=%s message=%s",
                org_id or "-",
                upload_uuid,
                object_id,
                code,
                msg,
            )
            raise IngestionTerminalFailure() from e
        if upsert_attempted and org_id:
            try:
                _cleanup_partial_vectors(config=config, org_id=org_id, bucket=bucket, key=key)
            except Exception:
                logger.exception(
                    "Vector cleanup failed after ingestion error org=%s bucket=%s key=%s",
                    org_id,
                    bucket,
                    key,
                )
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
