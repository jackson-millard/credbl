"""Word (.doc / .docx) → markdown via Llama Cloud Parse (image stripping only; no full PDF OCR cleaning)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal

from llama_index.core import Document

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.utils import ParseTier
from credbl_ai_extract.backend.workerFunctions.llamaparse_markdown import (
    DEFAULT_AGENTIC_OPTIONS,
    DEFAULT_OUTPUT_OPTIONS,
    DEFAULT_PROCESSING_OPTIONS,
    run_llama_parse_markdown,
    strip_markdown_images,
)
from llama_cloud.types.parsing_create_params import (
    AgenticOptions,
    OutputOptions,
    ProcessingOptions,
)

SourceFormat = Literal["doc", "docx"]

_DOC_MIME = "application/msword"
_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _word_format_and_mime(original_filename: str) -> tuple[SourceFormat, str]:
    ext = Path(original_filename).suffix.lower()
    if ext == ".docx":
        return "docx", _DOCX_MIME
    if ext == ".doc":
        return "doc", _DOC_MIME
    raise ValueError(
        f"Unsupported Word extension {ext!r}; expected .doc or .docx (filename={original_filename!r})."
    )


def _multipart_filename(original_filename: str, source_format: SourceFormat) -> str:
    base = Path(original_filename).name.strip()
    if not base or base in {".", ".."}:
        return f"document.{source_format}"
    if Path(base).suffix.lower() not in (".doc", ".docx"):
        return f"{Path(base).stem}.{source_format}" if Path(base).stem else f"document.{source_format}"
    return base


def word_bytes_to_markdown_documents(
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
    """Parse Word bytes to markdown via LlamaParse (per-page ``Document`` list).

    Strips markdown/HTML image embeds (same as PDF pipeline) but does not apply full PDF OCR cleaning.

    Legacy ``.doc`` support depends on Llama Cloud; failures surface as ``RuntimeError`` from the client.
    """
    source_format, mime = _word_format_and_mime(original_filename)
    upload_name = _multipart_filename(original_filename, source_format)
    run = run_llama_parse_markdown(
        (upload_name, doc_bytes, mime),
        tier=tier,
        version=version,
        output_options=output_options,
        processing_options=processing_options,
        agentic_options=agentic_options,
        parse_timeout=parse_timeout,
        log_bytes_label="word",
    )

    documents: list[Document] = []
    for page in run.pages:
        page_text = strip_markdown_images(page.markdown.replace("\r\n", "\n")).strip()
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
