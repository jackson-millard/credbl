from __future__ import annotations

from datetime import datetime
import os
import re
from typing import List, Literal, Tuple
from html import unescape

from llama_cloud import LlamaCloud
from llama_index.core import Document

from credible_ai_extract.backend.document_types import DocumentType
from credible_ai_extract.backend.utils import require_llama_cloud_api_key
from llama_cloud.types.parsing_create_params import (
    AgenticOptions,
    OutputOptions,
    ProcessingOptions,
)

_CONTENT_GUIDELINE = (
    "Extract only meaningful document content. "
    "Ignore decorative or marketing text inside photos, logos, "
    "background images, watermarks, and illustrations. "
    "Keep text from charts, tables, maps, floor plans, and labeled figures "
    "only when it is relevant to the document."
)

ParseTier = Literal["fast", "cost_effective", "agentic", "agentic_plus"]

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


def _llama_cloud_project_id() -> str | None:
    v = (os.getenv("LLAMA_CLOUD_PROJECT_ID") or "").strip()
    return v or None


def _llama_cloud_organization_id() -> str | None:
    v = (os.getenv("LLAMA_CLOUD_ORGANIZATION_ID") or "").strip()
    return v or None


def _default_tier() -> ParseTier:
    raw = (os.getenv("CREDIBLE_LLAMA_PARSE_TIER") or "agentic_plus").strip().lower()
    if raw in ("fast", "cost_effective", "agentic", "agentic_plus"):
        return raw  # type: ignore[return-value]
    return "agentic_plus"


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
    ``tier`` defaults to env ``CREDIBLE_LLAMA_PARSE_TIER`` or ``agentic_plus``.
    """
    api_key = require_llama_cloud_api_key()
    project_id = _llama_cloud_project_id()
    organization_id = _llama_cloud_organization_id()
    resolved_tier = tier if tier is not None else _default_tier()

    out_opts = output_options if output_options is not None else DEFAULT_OUTPUT_OPTIONS
    proc_opts = processing_options if processing_options is not None else DEFAULT_PROCESSING_OPTIONS
    agent_opts = agentic_options if agentic_options is not None else DEFAULT_AGENTIC_OPTIONS

    timeout = parse_timeout
    if timeout is None:
        timeout = float(os.getenv("CREDIBLE_LLAMA_PARSE_TIMEOUT", "7200"))

    client = LlamaCloud(api_key=api_key)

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
        raise RuntimeError(
            f"Llama Cloud parse job {result.job.id} returned no markdown (job status={result.job.status})"
        )

    pages = result.markdown.pages
    raw_parts: list[str] = []
    for page in pages:
        md = getattr(page, "markdown", None)
        if isinstance(md, str) and md.strip():
            raw_parts.append(md.strip())
        err = getattr(page, "error", None)
        if err:
            raw_parts.append(f"\n<!-- page {getattr(page, 'page_number', '?')} error: {err} -->\n")

    combined_raw = "\n\n---\n\n".join(raw_parts) if raw_parts else ""
    table_optimized = _replace_html_tables_for_retrieval(combined_raw)
    cleaned = _clean_markdown(table_optimized)

    return [
        Document(
            text=cleaned,
            metadata={
                "document_type": doc_type.key,
                "source_format": "pdf",
                "parsed_format": result_type,
                "page_or_doc_index": 0,
                "content_kind": "document_markdown",
                "llama_parse_job_id": result.job.id,
                "llama_parse_tier": resolved_tier,
            },
        )
    ]

def _clean_markdown(text: str) -> str:
    """Clean up markdown text to remove noise and improve readability."""
    text = text.replace("\r\n", "\n")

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

def _replace_html_tables_for_retrieval(markdown: str) -> str:
    """
    Replace raw HTML tables with simpler markdown that embeds better.

    MVP behavior:
    - 2-column tables -> bullet key/value lines
    - header-based multi-column tables -> one small record block per row
    - transposed summary tables -> label/value bullets
    - fallback -> pipe-delimited bullet rows
    """
    table_pattern = re.compile(r"<table.*?>.*?</table>", flags=re.IGNORECASE | re.DOTALL)

    def _sub(match: re.Match[str]) -> str:
        table_html = match.group(0)
        rows = _parse_html_table_rows(table_html)
        if not rows:
            return ""

        return "\n\n" + _table_rows_to_retrieval_markdown(rows) + "\n\n"

    return table_pattern.sub(_sub, markdown)


def _parse_html_table_rows(table_html: str) -> list[list[str]]:
    row_matches = re.findall(
        r"<tr.*?>(.*?)</tr>",
        table_html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    rows: list[list[str]] = []
    for row_html in row_matches:
        cells = re.findall(
            r"<t[dh][^>]*>(.*?)</t[dh]>",
            row_html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned_cells = [_clean_html_table_cell(cell) for cell in cells]
        cleaned_cells = [cell for cell in cleaned_cells if cell]
        if cleaned_cells:
            rows.append(cleaned_cells)

    return rows


def _clean_html_table_cell(cell_html: str) -> str:
    text = re.sub(r"<.*?>", " ", cell_html, flags=re.DOTALL)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _table_rows_to_retrieval_markdown(rows: list[list[str]]) -> str:
    # Case 1: simple 2-column key/value table
    if rows and all(len(row) == 2 for row in rows):
        return "\n".join(f"- {key}: {value}" for key, value in rows)

    # Case 2: transposed table:
    # row 1 = values, row 2 = labels
    # e.g. $1,646,000 | 7.55% | $124,280
    #      TOTAL PRICE | CAP RATE | NOI
    if (
        len(rows) >= 2
        and len(rows[0]) == len(rows[1])
        and _looks_like_value_row(rows[0])
        and _looks_like_label_row(rows[1])
    ):
        values = rows[0]
        labels = rows[1]
        return "\n".join(
            f"- {_normalize_table_label(label)}: {value}"
            for label, value in zip(labels, values)
        )

    # Case 3: header row + data rows
    if len(rows) >= 2 and _looks_like_header_row(rows[0]):
        headers = rows[0]
        data_rows = rows[1:]

        record_blocks: list[str] = []
        for idx, row in enumerate(data_rows, start=1):
            padded_row = row + [""] * (len(headers) - len(row))
            pairs = [
                (headers[i], padded_row[i])
                for i in range(min(len(headers), len(padded_row)))
                if headers[i].strip() and padded_row[i].strip()
            ]
            if not pairs:
                continue

            record_title = pairs[0][1]
            block_lines = [f"Record {idx}: {record_title}"]
            for key, value in pairs:
                block_lines.append(f"- {_normalize_table_label(key)}: {value}")
            record_blocks.append("\n".join(block_lines))

        if record_blocks:
            return "\n\n".join(record_blocks)

    # Fallback
    return "\n".join("- " + " | ".join(row) for row in rows)


def _normalize_table_label(label: str) -> str:
    label = label.strip()
    label = re.sub(r"\s+", " ", label)
    return label.title() if label.isupper() else label


def _looks_like_value_row(row: list[str]) -> bool:
    valueish = sum(1 for cell in row if re.search(r"\d|\$|%", cell))
    return valueish >= max(1, len(row) // 2)


def _looks_like_label_row(row: list[str]) -> bool:
    labelish = sum(
        1
        for cell in row
        if re.search(r"[A-Za-z]", cell) and not re.fullmatch(r"[\d$,.%()-]+", cell)
    )
    return labelish >= max(1, len(row) // 2)


def _looks_like_header_row(row: list[str]) -> bool:
    headerish = sum(
        1
        for cell in row
        if re.search(r"[A-Za-z]", cell) and len(cell) <= 80
    )
    return headerish >= max(1, len(row) // 2)

def _table_to_row_documents(text: str, metadata: dict) -> List[Document]:
    tables = _extract_markdown_tables(text)
    out: List[Document] = []

    for table_idx, table in enumerate(tables):
        rows = [r for r in table if not _is_separator_row(r)]
        if len(rows) < 2:
            continue

        header = rows[0]
        body_rows = rows[1:]

        for row_idx, row in enumerate(body_rows):
            if len(row) != len(header):
                continue

            pairs = list(zip(header, row))
            parts: List[str] = []

            for key, value in pairs:
                key = key.strip()
                value = value.strip()
                if not key or not value:
                    continue

                raw_value, normalized_value = _normalize_value(key, value)

                if raw_value != normalized_value:
                    parts.append(f"{key}: {raw_value} (normalized: {normalized_value})")
                else:
                    parts.append(f"{key}: {raw_value}")

            if not parts:
                continue

            out.append(
                Document(
                    text="\n".join(parts),
                    metadata={
                        **metadata,
                        "content_kind": "table_row",
                        "table_index": table_idx,
                        "row_index": row_idx,
                        "table_columns": header,
                    },
                )
            )

    return out

def _normalize_value(key: str, value: str) -> Tuple[str, str]:
    raw = value.strip()

    if "date" in key.lower():
        for fmt in ("%m/%d/%y", "%m/%d/%Y"):
            try:
                dt = datetime.strptime(raw, fmt)
                return raw, dt.date().isoformat()
            except ValueError:
                pass

    if any(term in key.lower() for term in ["rent", "reimbursements", "price", "income"]):
        numeric = raw.replace("$", "").replace(",", "").strip()
        if re.fullmatch(r"\d+(\.\d+)?", numeric):
            return raw, numeric

    return raw, raw

def _extract_markdown_tables(text: str) -> list[list[list[str]]]:
    """
    Returns a list of tables.
    Each table is a list of rows.
    Each row is a list of cell strings.
    """
    lines = text.splitlines()
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []

    def is_table_line(line: str) -> bool:
        s = line.strip()
        return s.startswith("|") and s.endswith("|")

    for line in lines:
        if is_table_line(line):
            cells = [c.strip() for c in line.strip()[1:-1].split("|")]
            current.append(cells)
        else:
            if len(current) >= 2:
                tables.append(current)
            current = []

    if len(current) >= 2:
        tables.append(current)

    return tables

def _is_separator_row(row: list[str]) -> bool:
    return all(re.fullmatch(r"[:\- ]+", cell or "") for cell in row)

def _split_markdown_into_sections(text: str) -> List[Tuple[str, str]]:
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
    matches = list(heading_re.finditer(text))

    if not matches:
        return [("ROOT", text.strip())]

    sections: List[Tuple[str, str]] = []

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections

def _remove_markdown_tables(text: str) -> str:
    lines = text.splitlines()
    kept: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            continue
        kept.append(line)

    return "\n".join(kept)


def _has_meaningful_prose(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    non_heading_lines = [line for line in lines if not line.startswith("#")]
    if not non_heading_lines:
        return False

    joined = " ".join(non_heading_lines)
    return len(joined) >= 40