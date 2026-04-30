from __future__ import annotations

import logging
import os
import re
from typing import List
from llama_cloud import LlamaCloud
from llama_index.core import Document

from credbl_ai_extract.backend.document_types import DocumentType
from llama_cloud.types.parsing_create_params import (
    AgenticOptions,
    OutputOptions,
    ProcessingOptions,
)
from credbl_ai_extract.backend.utils import ParseTier, llama_cloud_project_id, llama_cloud_organization_id, default_tier, require_llama_cloud_api_key

logger = logging.getLogger(__name__)

_CONTENT_GUIDELINE = (
    "Extract only meaningful document content. "
    "Ignore decorative or marketing text inside photos, logos, "
    "background images, watermarks, and illustrations. "
    "Keep text from charts, tables, maps, floor plans, and labeled figures "
    "only when it is relevant to the document."
)

DEFAULT_OUTPUT_OPTIONS: OutputOptions = {
    "markdown": {
        "annotate_links": True,
        "tables": {"compact_markdown_tables": True},
    }
}

DEFAULT_PROCESSING_OPTIONS: ProcessingOptions = {
    "ignore": {
        "ignore_text_in_image": True,
        "ignore_diagonal_text": True,
    }
}

DEFAULT_AGENTIC_OPTIONS: AgenticOptions = {"custom_prompt": _CONTENT_GUIDELINE}

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+")
# Page joins and parser noise — not real body content for orphan-heading detection.
_THEMATIC_BREAK_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_HTML_COMMENT_LINE_RE = re.compile(r"^\s*<!--.*?-->\s*$")

def pdf_bytes_to_markdown_documents(
    pdf_bytes: bytes,
    *,
    doc_type: DocumentType,
    result_type: str,
    tier: ParseTier | None = None,
    version: str = "latest",
    output_options: OutputOptions | None = None,
    processing_options: ProcessingOptions | None = None,
    agentic_options: AgenticOptions | None = None,
    parse_timeout: float | None = None,
) -> List[Document]:
    """Parse PDF bytes to markdown using Llama Cloud ``client.parsing.parse`` (v2 multipart API).

    Matches the documented pattern: ``LlamaCloud(api_key=...)``, then ``parsing.parse`` with
    ``upload_file``, ``tier``, ``version``, and nested ``output_options`` / ``processing_options``.

    ``result_type`` is recorded on document metadata only (markdown is always requested).
    ``tier`` defaults to env ``CREDBLLLAMA_PARSE_TIER`` or ``agentic_plus``.
    """
    api_key = require_llama_cloud_api_key()
    project_id = llama_cloud_project_id()
    organization_id = llama_cloud_organization_id()
    resolved_tier = tier if tier is not None else default_tier()

    out_opts = output_options if output_options is not None else DEFAULT_OUTPUT_OPTIONS
    proc_opts = processing_options if processing_options is not None else DEFAULT_PROCESSING_OPTIONS
    agent_opts = agentic_options if agentic_options is not None else DEFAULT_AGENTIC_OPTIONS

    timeout = parse_timeout
    if timeout is None:
        timeout = float(os.getenv("CREDBL_LLAMA_PARSE_TIMEOUT", "7200"))

    client = LlamaCloud(api_key=api_key)
    logger.info(
        "LlamaParse request tier=%s pdf_bytes=%d timeout_s=%s project_id=%s",
        resolved_tier,
        len(pdf_bytes),
        timeout,
        project_id or "(default)",
    )

    parse_kw: dict = {
        "upload_file": ("document.pdf", pdf_bytes, "application/pdf"),
        "tier": resolved_tier,
        "version": version,
        "output_options": out_opts,
        "processing_options": proc_opts,
        "agentic_options": agent_opts,
        "expand": ["markdown"],
        "timeout": timeout,
    }
    if project_id is not None:
        parse_kw["project_id"] = project_id
    if organization_id is not None:
        parse_kw["organization_id"] = organization_id

    result = client.parsing.parse(**parse_kw)

    if result.markdown is None:
        logger.error(
            "LlamaParse returned no markdown job_id=%s status=%s",
            result.job.id,
            getattr(result.job, "status", ""),
        )
        raise RuntimeError(
            f"Llama Cloud parse job {result.job.id} returned no markdown (job status={result.job.status})"
        )

    pages = result.markdown.pages
    logger.info(
        "LlamaParse done job_id=%s status=%s pages=%d combined_raw_chars=%d",
        result.job.id,
        getattr(result.job, "status", ""),
        len(pages),
        sum(
            len(getattr(p, "markdown", "") or "")
            for p in pages
            if getattr(p, "markdown", None)
        ),
    )
    documents: list[Document] = []
    for i, page in enumerate(pages):
        md = getattr(page, "markdown", None)
        if not (isinstance(md, str) and md.strip()):
            continue
        page_number = getattr(page, "page_number", None)
        page_text = _clean_markdown(md.strip())
        if not page_text:
            continue
        documents.append(
            Document(
                text=page_text,
                metadata={
                    "document_type": doc_type.key,
                    "source_format": "pdf",
                    "parsed_format": result_type,
                    "page_or_doc_index": i,
                    "page_number": page_number,
                    "content_kind": "document_markdown",
                    "llama_parse_job_id": result.job.id,
                    "llama_parse_tier": resolved_tier,
                },
            )
        )
    return documents

def _clean_markdown(text: str) -> str:
    """Clean up markdown text to remove noise and improve readability."""
    text = text.replace("\r\n", "\n")
    text = _strip_markdown_images(text)
    text = _drop_orphan_headings(text)
    text = _collapse_stacked_page_join_rules(text)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = text.splitlines()
    kept: list[str] = []

    for line in lines:
        stripped = line.strip()

        # Keep empty lines
        if not stripped:
            kept.append("")
            continue

        # Keep headings and table lines
        if stripped.startswith("#") or stripped.startswith("|"):
            kept.append(line)
            continue

        # Drop obvious OCR/layout garbage: very short all-caps fragments or isolated tokens
        if _looks_like_layout_noise(stripped):
            continue

        kept.append(line)

    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned

def _strip_markdown_images(text: str) -> str:
    """Remove embedded images from parser output (alt text + image reference)."""
    # Inline: ![description](path_or_url)
    text = re.sub(r"!\[[^\]]*\]\(\s*[^)]*\)", "", text)
    # Reference-style: ![alt][ref]
    text = re.sub(r"!\[[^\]]*\]\[[^\]]*\]", "", text)
    # HTML images if the parser emits them
    text = re.sub(r"<img\b[^>]*>", "", text, flags=re.IGNORECASE)
    return text


def _atx_heading_level(line: str) -> int | None:
    s = line.strip()
    m = _ATX_HEADING_RE.match(s)
    if not m:
        return None
    return len(m.group(1))


def _section_until_next_heading(lines: list[str], start_after: int, level: int) -> tuple[int, int]:
    """Return [start, end) line indices for content after a heading until next ATX heading with level <= ``level``."""
    n = len(lines)
    k = start_after
    while k < n:
        hl = _atx_heading_level(lines[k])
        if hl is not None and hl <= level:
            break
        k += 1
    return (start_after, k)


def _line_counts_as_section_body(line: str) -> bool:
    """Non-empty line that is not layout-only (hr, HTML comment); headings handled by caller."""
    s = line.strip()
    if not s:
        return False
    if _THEMATIC_BREAK_RE.match(s) or _HTML_COMMENT_LINE_RE.match(s):
        return False
    return True


def _section_has_substance(region: list[str], parent_level: int) -> bool:
    """True if region has a deeper heading, table row, list, or other non-empty body line."""
    for line in region:
        if not _line_counts_as_section_body(line):
            continue
        hl = _atx_heading_level(line)
        if hl is not None:
            if hl > parent_level:
                return True
            continue
        return True
    return False


def _drop_orphan_headings_once(text: str) -> str:
    """Single pass: remove ATX headings whose section (until next same-or-higher-level heading) is empty."""
    lines = text.splitlines()
    if not lines:
        return text

    remove: set[int] = set()
    for idx, line in enumerate(lines):
        hl = _atx_heading_level(line)
        if hl is None:
            continue
        start, end = _section_until_next_heading(lines, idx + 1, hl)
        region = lines[start:end]
        if not _section_has_substance(region, hl):
            remove.add(idx)

    out = [ln for i, ln in enumerate(lines) if i not in remove]
    return "\n".join(out)


def _drop_orphan_headings(text: str) -> str:
    """Remove orphan headings; repeat until fixed point so nested empties cascade (e.g. empty ## then empty #)."""
    max_passes = max(len(text.splitlines()), 8) + 1
    for _ in range(max_passes):
        nxt = _drop_orphan_headings_once(text)
        if nxt == text:
            return text
        text = nxt
    return text


def _collapse_stacked_page_join_rules(text: str) -> str:
    """After orphan headings are removed, multiple ``---`` page joins can sit adjacent; collapse to one gap."""
    text = re.sub(r"(?:\n\s*---\s*){2,}\n", "\n\n", text)
    return text

def _looks_like_layout_noise(line: str) -> bool:
    # Single token like "B", "4", "FACP"
    if re.fullmatch(r"[A-Z0-9]{1,5}", line):
        return True

    # Very short multi-token all-caps fragments with no punctuation
    tokens = line.split()
    if (
        len(tokens) <= 6
        and all(re.fullmatch(r"[A-Z0-9/&-]+", t) for t in tokens)
        and not any(ch in line for ch in ".:,;()$")
    ):
        return True

    return False
