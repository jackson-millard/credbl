from __future__ import annotations

import hashlib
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
from credbl_ai_extract.backend.workerFunctions.markdown_sections import (
    SectionContext,
    build_section_spans,
    extract_heading_candidate,
    node_start_offset,
    prepare_page_markdown,
    section_context_at_offset,
    table_caption_for_metadata,
)

logger = logging.getLogger(__name__)


def _chunk_id_prefix(document_metadata: NormalizedDocumentMetadata, object_id: str) -> str:
    if document_metadata.property_id:
        return document_metadata.property_id
    digest = hashlib.sha1(object_id.encode("utf-8")).hexdigest()[:12]
    return f"unresolved_{digest}"

# Image / layout commentary from the PDF pipeline; not useful for retrieval vs body text.
_DOCUMENT_ANALYSIS_RE = re.compile(
    r"<document_analysis>\s*[\s\S]*?</document_analysis>\s*",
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
    if len(lines) > 1 and not all(extract_heading_candidate(ln) is not None for ln in lines):
        return False
    if any(ln.startswith(("- ", "* ", "• ", "1.", "2.")) for ln in lines):
        return False
    words = stripped.split()
    if len(words) > 10:
        return False
    first = lines[0] if lines else ""
    return extract_heading_candidate(first) is not None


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


def _section_context_for_node(
    *,
    full_text: str,
    node_text: str,
    search_from: int,
    section_spans: list,
    carry_section: SectionContext | None,
    is_table: bool,
    node_meta: dict,
) -> tuple[SectionContext, str | None, int]:
    offset = node_start_offset(full_text, node_text, search_from)
    ctx = section_context_at_offset(section_spans, offset, carry_in=carry_section)
    table_caption = None
    if is_table:
        raw_caption = _section_title_from_table(node_meta, node_text)
        table_caption = table_caption_for_metadata(ctx.section_title, raw_caption)
    next_search = max(search_from, offset + 1) if offset >= search_from else search_from
    return ctx, table_caption, next_search


def _process_nodes(
    parsed: List[BaseNode],
    *,
    full_text: str,
    section_spans: list,
    carry_section: SectionContext | None,
    base_meta: dict,
    doc_type: DocumentType,
    chunk_id_prefix: str,
    chunk_ingested_at: str,
    chunk_index: int,
) -> tuple[List[BaseNode], int, SectionContext | None]:
    final_nodes: List[BaseNode] = []
    search_from = 0
    last_ctx = carry_section

    for node in parsed:
        node_meta = dict(node.metadata or {})
        is_table = _is_table_body_node(node_meta, node.text or "")

        if _is_header_only_text(node.text, is_table=is_table):
            _, _, search_from = _section_context_for_node(
                full_text=full_text,
                node_text=node.text or "",
                search_from=search_from,
                section_spans=section_spans,
                carry_section=last_ctx,
                is_table=False,
                node_meta=node_meta,
            )
            continue

        ctx, table_caption, search_from = _section_context_for_node(
            full_text=full_text,
            node_text=node.text or "",
            search_from=search_from,
            section_spans=section_spans,
            carry_section=last_ctx,
            is_table=is_table,
            node_meta=node_meta,
        )
        last_ctx = ctx

        meta_base = {
            **base_meta,
            **node_meta,
            "table_summary": node_meta.get("table_summary"),
            "is_table": is_table,
            "chunk_ingested_at": chunk_ingested_at,
        }
        chunk_meta = {
            **meta_base,
            "chunk_index": chunk_index,
            "chunk_id": f"{chunk_id_prefix}:{chunk_index}",
            "section_type": ctx.section_type,
            "section_title": ctx.section_title,
            "section_hierarchy": ctx.section_hierarchy,
        }
        if table_caption:
            chunk_meta["table_title"] = table_caption

        if is_table:
            node.metadata.update(chunk_meta)
            final_nodes.append(node)
            chunk_index += 1
            continue

        if len(node.text) > doc_type.chunk_size:
            sub_chunk_size = max(1, doc_type.chunk_size // 4)
            sub_overlap = min(doc_type.chunk_overlap, max(0, sub_chunk_size - 1))
            sub_parser = SentenceSplitter(
                chunk_size=sub_chunk_size,
                chunk_overlap=sub_overlap,
            )
            sub_nodes = sub_parser.get_nodes_from_documents([Document(text=node.text)])
            for sn in sub_nodes:
                sn.metadata.update(
                    {
                        **chunk_meta,
                        "chunk_index": chunk_index,
                        "chunk_id": f"{chunk_id_prefix}:{chunk_index}",
                    }
                )
                final_nodes.append(sn)
                chunk_index += 1
        else:
            node.metadata.update(chunk_meta)
            final_nodes.append(node)
            chunk_index += 1

    return final_nodes, chunk_index, last_ctx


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
    carry_section: SectionContext | None = None
    chunk_id_prefix = _chunk_id_prefix(document_metadata, object_id)

    for doc in documents:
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
            "resolved_canonical_address": document_metadata.resolved_canonical_address,
            "address_key": document_metadata.address_key,
            "latitude": document_metadata.latitude,
            "longitude": document_metadata.longitude,
            "property_resolution_status": document_metadata.property_resolution_status,
            "property_resolver": document_metadata.property_resolver,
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

        normalized_text = prepare_page_markdown(text)
        section_spans = build_section_spans(normalized_text)
        clean = Document(text=normalized_text, metadata=doc.metadata or {})
        parsed = _merge_orphan_table_prefaces(_NODE_PARSER.get_nodes_from_documents([clean]))
        page_nodes, chunk_index, carry_section = _process_nodes(
            parsed,
            full_text=normalized_text,
            section_spans=section_spans,
            carry_section=carry_section,
            base_meta=base_meta,
            doc_type=doc_type,
            chunk_id_prefix=chunk_id_prefix,
            chunk_ingested_at=chunk_ingested_at,
            chunk_index=chunk_index,
        )
        final_nodes.extend(page_nodes)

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
