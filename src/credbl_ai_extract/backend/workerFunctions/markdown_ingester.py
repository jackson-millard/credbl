from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import List

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownElementNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.metadata_ingestion import NormalizedDocumentMetadata

from credbl_ai_extract.backend.gemini_retry import call_with_gemini_retry
from credbl_ai_extract.backend.utils import build_chat_llm

logger = logging.getLogger(__name__)

# Image / layout commentary from the PDF pipeline; not useful for retrieval vs body text.
_DOCUMENT_ANALYSIS_RE = re.compile(
    r"<document_analysis>\s*[\s\S]*?</document_analysis>\s*",
    re.IGNORECASE,
)

_U_HEADING_RE = re.compile(r"^\s*<u>([^<]+)</u>\s*$", re.IGNORECASE)
_SIMPLE_HTML_RE = re.compile(r"</?u>", re.IGNORECASE)
_DOCUMENT_PART_LINE_RE = re.compile(
    r"^#*\s*document part \d+/\d+\s*$",
    re.IGNORECASE,
)
_TABLE_TITLE_FROM_SUMMARY_RE = re.compile(
    r"with the following table title:\s*([^\n,][^\n]*?)\s*,?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_TH_CELL_RE = re.compile(r"<th\b[^>]*>([\s\S]*?)</th>", re.IGNORECASE)

_NODE_PARSER = MarkdownElementNodeParser(
    num_workers=8,
    llm=build_chat_llm(),
)

# Normalized OM-style section labels → stable section_type for metadata / RAG.
_SECTION_TYPE_BY_NORMALIZED_KEY: dict[str, str] = {
    "executive summary": "executive_summary",
    "investment highlights": "investment_highlights",
    "tenant summary": "tenant_summary",
    "operating data": "operating_data",
    "returns": "returns",
    "property overview": "property_overview",
    "site overview": "site_overview",
    "demographics": "demographics",
    "location overview": "location_overview",
    "sale comparables": "sale_comparables",
    "lease comparables": "lease_comparables",
    "rent roll": "rent_roll",
    "financial summary": "financial_summary",
    "income": "income_statement",
    "expenses": "expenses",
    "capitalization": "capitalization",
    "financing": "financing",
}


def _normalize_section_key(title: str) -> str:
    t = title.strip().lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _section_type_for_title(title: str) -> str:
    key = _normalize_section_key(title)
    return _SECTION_TYPE_BY_NORMALIZED_KEY.get(key, "other")


def _strip_outer_u_html(line: str) -> str:
    m = _U_HEADING_RE.match(line.strip())
    if m:
        return m.group(1).strip()
    return _SIMPLE_HTML_RE.sub("", line).strip()


def _extract_heading_candidate(first_line: str) -> str | None:
    """Best-effort heading from the first line of a chunk (markdown, <u>, short titles)."""
    raw = first_line.strip()
    if not raw:
        return None
    if raw.startswith("#"):
        raw = raw.lstrip("#").strip()
        if not raw:
            return None
    raw = _strip_outer_u_html(raw)
    if not raw:
        return None
    if _DOCUMENT_PART_LINE_RE.match(raw):
        return None
    if len(raw) > 120:
        return None
    # Short ALL CAPS line (allow digits / common punctuation)
    letters = [c for c in raw if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(raw.split()) <= 12:
        return raw.strip()[:300]
    # Short title-case / single-line brochure heading
    words = raw.split()
    if len(words) <= 10 and len(raw) <= 100:
        if not any(w.startswith(("-", "*", "•")) for w in words):
            if raw.endswith("."):
                return None
            return raw.strip()[:300]
    return None


def _chunk_starts_with_document_part(text: str) -> bool:
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        return _DOCUMENT_PART_LINE_RE.match(s) is not None
    return False


def _infer_heading_from_chunk_start(text: str) -> tuple[str | None, str]:
    """Heading and section_type from the start of chunk text (first substantive line)."""
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if _DOCUMENT_PART_LINE_RE.match(s):
            continue
        cand = _extract_heading_candidate(s)
        if cand:
            return cand, _section_type_for_title(cand)
        break
    return None, "other"


def _extract_trusted_heading_for_following_table(text: str) -> tuple[str | None, str]:
    """Extract heading context from chunk text to apply to the immediately following table."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return None, "other"
    for i, line in enumerate(lines):
        if _DOCUMENT_PART_LINE_RE.match(line):
            scan_end = min(i + 8, len(lines))
            for j in range(i + 1, scan_end):
                cand = _extract_heading_candidate(lines[j])
                if cand:
                    return cand, _section_type_for_title(cand)
    heading, heading_type = _infer_heading_from_chunk_start(text)
    if heading:
        return heading, heading_type
    return None, "other"


def _is_header_only_text(text: str, *, is_table: bool) -> bool:
    """True when the chunk is only an isolated section title (no body to retrieve)."""
    if is_table:
        return False
    stripped = (text or "").strip()
    if not stripped:
        return False
    if len(stripped) > 100:
        return False
    lines = [ln.strip() for ln in stripped.split("\n") if ln.strip()]
    if len(lines) > 2:
        return False
    if len(lines) > 1 and not all(_extract_heading_candidate(ln) is not None for ln in lines):
        return False
    if any(ln.startswith(("- ", "* ", "• ", "1.", "2.")) for ln in lines):
        return False
    words = stripped.split()
    if len(words) > 10:
        return False
    # Require it to look like a heading we would extract
    first = lines[0] if lines else ""
    return _extract_heading_candidate(first) is not None


def _resolve_section_metadata(
    text: str,
    *,
    pending_title: str | None,
    pending_type: str,
    current_title: str | None,
    current_type: str,
) -> tuple[str | None, str, str | None, str, str | None, str]:
    """Return section fields, cleared pending, and updated carry-forward section for subsequent chunks."""
    own_title, own_type = _infer_heading_from_chunk_start(text)

    if pending_title:
        section_title, section_type = pending_title, pending_type
        new_pending_title, new_pending_type = None, "other"
        if own_title:
            section_title, section_type = own_title, own_type
        new_current_title = section_title
        new_current_type = section_type
        return section_title, section_type, new_pending_title, new_pending_type, new_current_title, new_current_type

    if own_title:
        return own_title, own_type, None, "other", own_title, own_type

    return current_title, current_type, None, "other", current_title, current_type


def _text_has_html_table(text: str) -> bool:
    return "<table" in (text or "").lower()


def _clean_inline_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "").strip()


def _extract_table_title_from_summary(summary: str | None) -> str | None:
    if not summary:
        return None
    m = _TABLE_TITLE_FROM_SUMMARY_RE.search(summary)
    if not m:
        return None
    cand = _clean_inline_html(m.group(1))
    if not cand:
        return None
    return re.sub(r"\s+", " ", cand).strip()[:300]


def _extract_table_title_from_first_th_row(table_html: str) -> str | None:
    if not table_html:
        return None
    low = table_html.lower()
    tr_start = low.find("<tr")
    if tr_start == -1:
        return None
    tr_end = low.find("</tr>", tr_start)
    row = table_html[tr_start:tr_end] if tr_end != -1 else table_html[tr_start:]
    headers = [_clean_inline_html(h) for h in _TH_CELL_RE.findall(row)]
    headers = [h for h in headers if h]
    if not headers:
        return None
    return " / ".join(headers[:5])[:300]


def _section_title_from_table(metadata: dict, text: str) -> str | None:
    table_summary = metadata.get("table_summary")
    from_summary = _extract_table_title_from_summary(table_summary)
    if from_summary:
        return from_summary
    table_html = metadata.get("table_df")
    if not isinstance(table_html, str):
        table_html = text or ""
    return _extract_table_title_from_first_th_row(table_html)


def _is_table_body_node(metadata: dict, text: str) -> bool:
    if metadata.get("table_df") or metadata.get("table_summary"):
        return True
    return _text_has_html_table(text)


def _is_orphan_table_preface(metadata: dict, text: str) -> bool:
    """MarkdownElementNodeParser often emits prose+col_schema before a separate table_df node."""
    if _text_has_html_table(text):
        return False
    if metadata.get("table_df") or metadata.get("table_summary"):
        return False
    if metadata.get("col_schema"):
        return True
    stripped = (text or "").strip()
    if len(stripped) > 900:
        return False
    low = stripped.lower()
    if (low.startswith("this table") or low.startswith("the table ")) and "with the following columns" in low:
        return True
    return False


def _merge_orphan_table_prefaces(nodes: List[BaseNode]) -> List[BaseNode]:
    """Drop col_schema-only (or prose-only) nodes that duplicate the next table chunk; merge col_schema forward."""
    out: List[BaseNode] = []
    i = 0
    while i < len(nodes):
        meta = dict(nodes[i].metadata or {})
        text = nodes[i].text or ""
        if _is_orphan_table_preface(meta, text):
            col_parts: list[str] = []
            j = i
            while j < len(nodes):
                mj = dict(nodes[j].metadata or {})
                tj = nodes[j].text or ""
                if not _is_orphan_table_preface(mj, tj):
                    break
                cs = mj.get("col_schema")
                if isinstance(cs, str) and cs.strip():
                    col_parts.append(cs.strip())
                j += 1
            if j < len(nodes):
                mj = dict(nodes[j].metadata or {})
                tj = nodes[j].text or ""
                if _is_table_body_node(mj, tj):
                    if col_parts and not mj.get("col_schema"):
                        nodes[j].metadata = {
                            **mj,
                            "col_schema": "\n\n---\n\n".join(col_parts),
                        }
                    i = j
                else:
                    out.append(nodes[i])
                    i += 1
                    continue
            else:
                out.append(nodes[i])
                i += 1
                continue
        out.append(nodes[i])
        i += 1
    return out


def markdown_documents_to_nodes(
    documents: List[Document],
    *,
    doc_type: DocumentType,
    bucket: str,
    key: str,
    object_id: str,
    document_metadata: NormalizedDocumentMetadata,
    org_id: str,
    chunk_ingested_at: str,
) -> List[BaseNode]:
    """Split markdown with LlamaIndex ``MarkdownElementNodeParser`` (leaf nodes only), attach OM metadata."""

    final_nodes: List[BaseNode] = []
    chunk_index = 0

    for doc in documents:
        pending_section_title = None
        pending_section_type = "other"
        pending_table_section_title = None
        pending_table_section_type = "other"
        current_section_title = None
        current_section_type = "other"

        page_number = doc.metadata.get("page_number")
        page_start = doc.metadata.get("page_start")
        page_end = doc.metadata.get("page_end")
        page_range_meta = {}
        if page_start is not None:
            page_range_meta["page_start"] = page_start
        if page_end is not None:
            page_range_meta["page_end"] = page_end
        base_meta = {
            **doc.metadata,
            "org_id": org_id,
            "bucket": doc.metadata.get("bucket", bucket),
            "key": doc.metadata.get("key", key),
            "document_type": doc.metadata.get("document_type", doc_type.key),
            "object_id": doc.metadata.get("object_id", object_id),
            "property_id": document_metadata.property_id,
            "property_address": document_metadata.property_address,
            "city": document_metadata.city,
            "state": document_metadata.state,
            "zip": document_metadata.zip,
            "market": document_metadata.market,
            "submarket": document_metadata.submarket,
            "owner": document_metadata.owner,
            "source_file": document_metadata.source_file,
            "upload_file_name": document_metadata.upload_file_name,
            "page_number": page_number,
            **page_range_meta,
        }
        text = _DOCUMENT_ANALYSIS_RE.sub("", doc.text or "").strip()
        if not text.strip():
            continue
        clean = Document(text=text, metadata=doc.metadata or {})
        parsed = _merge_orphan_table_prefaces(_NODE_PARSER.get_nodes_from_documents([clean]))

        for node in parsed:
            node_meta = dict(node.metadata or {})
            is_table = _is_table_body_node(node_meta, node.text or "")

            if is_table and pending_table_section_title:
                table_section_title = pending_table_section_title
                table_section_type = pending_table_section_type
                pending_table_section_title = None
                pending_table_section_type = "other"
            elif is_table:
                own_title, own_type = _infer_heading_from_chunk_start(node.text or "")
                if own_title:
                    table_section_title = own_title
                    table_section_type = own_type
                else:
                    table_section_title = _section_title_from_table(node_meta, node.text or "")
                    table_section_type = (
                        _section_type_for_title(table_section_title)
                        if table_section_title
                        else "other"
                    )
            else:
                table_context_title, table_context_type = _extract_trusted_heading_for_following_table(
                    node.text or ""
                )
                if table_context_title:
                    pending_table_section_title = table_context_title
                    pending_table_section_type = table_context_type
                elif _chunk_starts_with_document_part(node.text or ""):
                    pending_table_section_title = None
                    pending_table_section_type = "other"

            if _is_header_only_text(node.text, is_table=is_table):
                ht, hty = _infer_heading_from_chunk_start(node.text)
                if ht:
                    pending_section_title = ht
                    pending_section_type = hty
                    current_section_title = ht
                    current_section_type = hty
                continue

            meta_base = {
                **base_meta,
                **node_meta,
                "table_summary": node_meta.get("table_summary"),
                "is_table": is_table,
                "chunk_ingested_at": chunk_ingested_at,
            }

            if is_table:
                node.metadata.update(
                    {
                        **meta_base,
                        "chunk_index": chunk_index,
                        "chunk_id": f"{document_metadata.property_id}:{chunk_index}",
                        "section_type": table_section_type,
                        "section_title": table_section_title,
                        "section_hierarchy": table_section_title,
                    }
                )
                final_nodes.append(node)
                chunk_index += 1
                continue

            if len(node.text) > doc_type.chunk_size and not is_table:
                sub_chunk_size = max(1, doc_type.chunk_size // 4)
                sub_overlap = min(doc_type.chunk_overlap, max(0, sub_chunk_size - 1))
                sub_parser = SentenceSplitter(
                    chunk_size=sub_chunk_size,
                    chunk_overlap=sub_overlap,
                )
                sub_nodes = sub_parser.get_nodes_from_documents([Document(text=node.text)])
                for sn in sub_nodes:
                    (
                        section_title,
                        section_type,
                        pending_section_title,
                        pending_section_type,
                        current_section_title,
                        current_section_type,
                    ) = _resolve_section_metadata(
                        sn.text,
                        pending_title=pending_section_title,
                        pending_type=pending_section_type,
                        current_title=current_section_title,
                        current_type=current_section_type,
                    )
                    sn.metadata.update(
                        {
                            **meta_base,
                            "chunk_index": chunk_index,
                            "chunk_id": f"{document_metadata.property_id}:{chunk_index}",
                            "section_type": section_type,
                            "section_title": section_title,
                            "section_hierarchy": section_title,
                        }
                    )
                    final_nodes.append(sn)
                    chunk_index += 1
            else:
                (
                    section_title,
                    section_type,
                    pending_section_title,
                    pending_section_type,
                    current_section_title,
                    current_section_type,
                ) = _resolve_section_metadata(
                    node.text,
                    pending_title=pending_section_title,
                    pending_type=pending_section_type,
                    current_title=current_section_title,
                    current_type=current_section_type,
                )
                node.metadata.update(
                    {
                        **meta_base,
                        "chunk_index": chunk_index,
                        "chunk_id": f"{document_metadata.property_id}:{chunk_index}",
                        "section_type": section_type,
                        "section_title": section_title,
                        "section_hierarchy": section_title,
                    }
                )
                final_nodes.append(node)
                chunk_index += 1

    return final_nodes


def ingest_markdown_documents_to_qdrant(
    documents: List[Document],
    *,
    doc_type: DocumentType,
    bucket: str,
    key: str,
    object_id: str,
    document_metadata: NormalizedDocumentMetadata,
    org_id: str,
    embed_model: GoogleGenAIEmbedding,
    vector_store: QdrantVectorStore,
) -> int:
    """Chunk markdown with hierarchical sentence splitting, embed, upsert via Qdrant."""
    logger.info(
        "ingest_markdown start object_id=%s org=%s doc_type=%s source_docs=%d",
        object_id,
        org_id,
        doc_type.key,
        len(documents),
    )

    def _ingest_once() -> int:
        chunk_ingested_at = datetime.now(timezone.utc).isoformat()
        nodes = markdown_documents_to_nodes(
            documents,
            doc_type=doc_type,
            bucket=bucket,
            key=key,
            object_id=object_id,
            document_metadata=document_metadata,
            org_id=org_id,
            chunk_ingested_at=chunk_ingested_at,
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        logger.info(
            "ingest_markdown embedding object_id=%s org=%s nodes=%d",
            object_id,
            org_id,
            len(nodes),
        )
        VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=False,
        )
        return len(nodes)

    n = call_with_gemini_retry(
        _ingest_once,
        operation_name=f"ingest_markdown object_id={object_id}",
    )
    logger.info(
        "ingest_markdown done object_id=%s org=%s nodes_upserted=%d",
        object_id,
        org_id,
        n,
    )
    return n
