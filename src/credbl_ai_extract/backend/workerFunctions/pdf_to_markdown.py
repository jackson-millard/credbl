from __future__ import annotations

import re
from typing import List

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

# Re-export for callers/tests that imported from this module.
__all__ = [
    "DEFAULT_AGENTIC_OPTIONS",
    "DEFAULT_OUTPUT_OPTIONS",
    "DEFAULT_PROCESSING_OPTIONS",
    "pdf_bytes_to_markdown_documents",
]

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

    ``result_type`` is recorded on document metadata only (markdown is always requested).
    ``tier`` defaults to env ``CREDBL_LLAMA_PARSE_TIER`` or ``agentic_plus``.
    """
    run = run_llama_parse_markdown(
        ("document.pdf", pdf_bytes, "application/pdf"),
        tier=tier,
        version=version,
        output_options=output_options,
        processing_options=processing_options,
        agentic_options=agentic_options,
        parse_timeout=parse_timeout,
        log_bytes_label="pdf",
    )

    documents: list[Document] = []
    for page in run.pages:
        page_text = _clean_markdown(page.markdown)
        if not page_text:
            continue
        documents.append(
            Document(
                text=page_text,
                metadata={
                    "document_type": doc_type.key,
                    "source_format": "pdf",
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


def _clean_markdown(text: str) -> str:
    """Clean up markdown text to remove noise and improve readability."""
    text = text.replace("\r\n", "\n")
    text = strip_markdown_images(text)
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
