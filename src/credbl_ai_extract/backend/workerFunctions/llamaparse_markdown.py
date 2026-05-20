"""Shared Llama Cloud parsing → per-page markdown (no document-type-specific cleaning)."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from llama_cloud import LlamaCloud
from llama_cloud.types.parsing_create_params import (
    AgenticOptions,
    OutputOptions,
    ProcessingOptions,
)

from credbl_ai_extract.backend.utils import (
    ParseTier,
    default_tier,
    llama_cloud_organization_id,
    llama_cloud_project_id,
    require_llama_cloud_api_key,
)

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
    },
    "spatial_text": {
        "preserve_layout_alignment_across_pages": True,
    },
}

DEFAULT_PROCESSING_OPTIONS: ProcessingOptions = {
    "ignore": {
        "ignore_text_in_image": True,
        "ignore_diagonal_text": True,
    }
}

DEFAULT_AGENTIC_OPTIONS: AgenticOptions = {"custom_prompt": _CONTENT_GUIDELINE}


def strip_markdown_images(text: str) -> str:
    """Remove embedded images from parser output (alt text + image reference)."""
    # Inline: ![description](path_or_url)
    text = re.sub(r"!\[[^\]]*\]\(\s*[^)]*\)", "", text)
    # Reference-style: ![alt][ref]
    text = re.sub(r"!\[[^\]]*\]\[[^\]]*\]", "", text)
    # HTML images if the parser emits them
    text = re.sub(r"<img\b[^>]*>", "", text, flags=re.IGNORECASE)
    return text


@dataclass(frozen=True)
class LlamaParseMarkdownPage:
    """One page (or logical page) of markdown from LlamaParse."""

    page_or_doc_index: int
    page_number: Any
    markdown: str


@dataclass(frozen=True)
class LlamaParseMarkdownRun:
    job_id: str
    job_status: str
    tier: ParseTier
    pages: list[LlamaParseMarkdownPage]


def run_llama_parse_markdown(
    upload_file: tuple[str, bytes, str],
    *,
    tier: ParseTier | None = None,
    version: str = "latest",
    output_options: OutputOptions | None = None,
    processing_options: ProcessingOptions | None = None,
    agentic_options: AgenticOptions | None = None,
    parse_timeout: float | None = None,
    log_bytes_label: str = "file",
) -> LlamaParseMarkdownRun:
    """Call Llama Cloud ``parsing.parse`` and return per-page markdown strings (trimmed, not cleaned)."""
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

    _, file_bytes, _mime = upload_file
    client = LlamaCloud(api_key=api_key)
    logger.info(
        "LlamaParse request tier=%s %s_bytes=%d timeout_s=%s project_id=%s",
        resolved_tier,
        log_bytes_label,
        len(file_bytes),
        timeout,
        project_id or "(default)",
    )

    parse_kw: dict[str, Any] = {
        "upload_file": upload_file,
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

    raw_pages = result.markdown.pages
    logger.info(
        "LlamaParse done job_id=%s status=%s pages=%d combined_raw_chars=%d",
        result.job.id,
        getattr(result.job, "status", ""),
        len(raw_pages),
        sum(
            len(getattr(p, "markdown", "") or "")
            for p in raw_pages
            if getattr(p, "markdown", None)
        ),
    )

    pages: list[LlamaParseMarkdownPage] = []
    for i, page in enumerate(raw_pages):
        md = getattr(page, "markdown", None)
        if not (isinstance(md, str) and md.strip()):
            continue
        pages.append(
            LlamaParseMarkdownPage(
                page_or_doc_index=i,
                page_number=getattr(page, "page_number", None),
                markdown=md.strip(),
            )
        )

    return LlamaParseMarkdownRun(
        job_id=result.job.id,
        job_status=str(getattr(result.job, "status", "")),
        tier=resolved_tier,
        pages=pages,
    )
