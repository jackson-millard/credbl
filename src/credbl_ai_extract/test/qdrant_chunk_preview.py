"""Test-only: build nodes with the same chunking rules as ``ingest_markdown_documents_to_qdrant``."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from llama_index.core import Document
from llama_index.core.schema import BaseNode

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.metadata_ingestion import NormalizedDocumentMetadata
from credbl_ai_extract.backend.workerFunctions.markdown_ingester import (
    markdown_documents_to_nodes,
)

_COMBINED_PAGE_SPLIT_RE = re.compile(r"\n\n---\n\n")
_DOCUMENT_PART_PREFIX_RE = re.compile(
    r"^##\s+Document part (\d+)/(\d+)\s*\n+",
    re.IGNORECASE,
)


def documents_from_markdown_text(
    text: str,
    *,
    doc_type: DocumentType,
    source_file: str | None = None,
) -> List[Document]:
    """Build LlamaIndex documents like the parse workers for chunk preview.

    Combined markdown from ``test_worker_pdf_to_markdown`` (``--markdown-out``) uses
    ``## Document part N/M`` headers separated by ``---``; that layout is split into one
    Document per page. Plain single-page markdown becomes one document.
    """
    raw = (text or "").strip()
    if not raw:
        return []

    parts = [p.strip() for p in _COMBINED_PAGE_SPLIT_RE.split(raw) if p.strip()]
    if len(parts) <= 1:
        return [_preview_document(raw, doc_type=doc_type, source_file=source_file)]

    pages: list[tuple[int, str]] = []
    for i, part in enumerate(parts):
        m = _DOCUMENT_PART_PREFIX_RE.match(part)
        if not m:
            return [_preview_document(raw, doc_type=doc_type, source_file=source_file)]
        page_number = int(m.group(1))
        body = part[m.end() :].strip()
        if body:
            pages.append((page_number, body))

    if not pages:
        return []

    documents: List[Document] = []
    for page_or_doc_index, (page_number, body) in enumerate(pages):
        documents.append(
            Document(
                text=body,
                metadata={
                    "source_file": source_file,
                    "document_type": doc_type.key,
                    "source_format": "pdf",
                    "page_or_doc_index": page_or_doc_index,
                    "page_number": page_number,
                    "content_kind": "document_markdown",
                },
            )
        )
    return documents


def documents_from_markdown_path(
    path: Path,
    *,
    doc_type: DocumentType,
) -> List[Document]:
    text = path.read_text(encoding="utf-8")
    return documents_from_markdown_text(
        text,
        doc_type=doc_type,
        source_file=str(path),
    )


def _preview_document(
    text: str,
    *,
    doc_type: DocumentType,
    source_file: str | None,
) -> Document:
    return Document(
        text=text,
        metadata={
            "source_file": source_file,
            "document_type": doc_type.key,
        },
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
) -> List[BaseNode]:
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
