"""CSV (.csv) → markdown via Llama Cloud Parse (no post-cleaning beyond newlines)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal

from llama_index.core import Document

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.utils import ParseTier
from credbl_ai_extract.backend.workerFunctions.llamaparse_markdown import run_llama_parse_markdown
from llama_cloud.types.parsing_create_params import (
    AgenticOptions,
    OutputOptions,
    ProcessingOptions,
)

SourceFormat = Literal["csv"]

_CSV_MIME = "text/csv"


def _multipart_filename(original_filename: str, source_format: SourceFormat) -> str:
    base = Path(original_filename).name.strip()
    if not base or base in {".", ".."}:
        return f"document.{source_format}"
    if Path(base).suffix.lower() != ".csv":
        return f"{Path(base).stem}.csv" if Path(base).stem else "document.csv"
    return base


def csv_bytes_to_markdown_documents(
    doc_bytes: bytes,
    *,
    original_filename: str,
    doc_type: DocumentType,
    result_type: str,
    tier: ParseTier | None = None,
    version: str = "latest",
    output_options: OutputOptions | None = None,
    processing_options: ProcessingOptions | None = None,
    agentic_options: AgenticOptions | None = None,
    parse_timeout: float | None = None,
) -> List[Document]:
    """Parse .csv bytes to markdown via LlamaParse (per-page ``Document`` list).

    No image stripping or PDF-style cleaning; only ``\\r\\n`` → ``\\n`` and strip per page.
    Llama Cloud must accept ``text/csv`` for your tier.
    """
    ext = Path(original_filename).suffix.lower()
    if ext != ".csv":
        raise ValueError(
            f"Unsupported extension {ext!r}; expected .csv (filename={original_filename!r})."
        )
    source_format: SourceFormat = "csv"
    upload_name = _multipart_filename(original_filename, source_format)
    run = run_llama_parse_markdown(
        (upload_name, doc_bytes, _CSV_MIME),
        tier=tier,
        version=version,
        output_options=output_options,
        processing_options=processing_options,
        agentic_options=agentic_options,
        parse_timeout=parse_timeout,
        log_bytes_label="csv",
    )

    documents: list[Document] = []
    for page in run.pages:
        page_text = page.markdown.replace("\r\n", "\n").strip()
        if not page_text:
            continue
        documents.append(
            Document(
                text=page_text,
                metadata={
                    "document_type": doc_type.key,
                    "source_format": source_format,
                    "parsed_format": result_type,
                    "page_or_doc_index": page.page_or_doc_index,
                    "page_number": page.page_number,
                    "content_kind": "document_markdown",
                    "llama_parse_job_id": str(run.job_id),
                    "llama_parse_tier": run.tier,
                },
            )
        )
    return documents
