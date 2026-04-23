"""Test-only: build TextNodes with the same chunking rules as ``ingest_markdown_documents_to_qdrant``."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from llama_index.core import Document
from llama_index.core.schema import TextNode

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.metadata_ingestion import NormalizedDocumentMetadata
from credbl_ai_extract.backend.workerFunctions.markdown_ingester import (
    markdown_documents_to_nodes,
)


def build_preview_text_nodes_for_markdown_documents(
    documents: List[Document],
    *,
    doc_type: DocumentType,
    bucket: str,
    key: str,
    object_id: str,
    document_metadata: NormalizedDocumentMetadata,
    org_id: str = "preview-org",
    chunk_ingested_at: str | None = None,
) -> List[TextNode]:
    ts = chunk_ingested_at or datetime.now(timezone.utc).isoformat()
    return markdown_documents_to_nodes(
        documents,
        doc_type=doc_type,
        bucket=bucket,
        key=key,
        object_id=object_id,
        document_metadata=document_metadata,
        org_id=org_id,
        chunk_ingested_at=ts,
    )
