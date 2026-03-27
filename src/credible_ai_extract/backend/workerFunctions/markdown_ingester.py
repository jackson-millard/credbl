

from __future__ import annotations

import re
from typing import List

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

from credible_ai_extract.backend.document_types import DocumentType

# Image / layout commentary from the PDF pipeline; not useful for retrieval vs body text.
_DOCUMENT_ANALYSIS_RE = re.compile(
    r"<document_analysis>\s*[\s\S]*?</document_analysis>\s*",
    re.IGNORECASE,
)

# Primary structural split: ATX headings (# … ######).
_HEADING_START = re.compile(r"(?m)^(?=#{1,6}\s)")

_RECORD_LINE = re.compile(r"(?m)^Record \d+:")

def ingest_markdown_documents_to_qdrant(
    documents: List[Document],
    *,
    doc_type: DocumentType,
    bucket: str,
    key: str,
    object_id: str,
    embed_model: GoogleGenAIEmbedding,
    vector_store: QdrantVectorStore,
) -> int:
    """Chunk markdown by structure (headings / Record blocks), embed, upsert via Qdrant."""
    max_chars = max(256, doc_type.chunk_size)
    nodes: List[TextNode] = []
    chunk_index = 0

    for doc in documents:
        base_meta = {
            **doc.metadata,
            "bucket": doc.metadata.get("bucket", bucket),
            "key": doc.metadata.get("key", key),
            "document_type": doc.metadata.get("document_type", doc_type.key),
            "object_id": doc.metadata.get("object_id", object_id),
        }
        text = doc.text or ""
        for chunk in _semantic_markdown_chunks(text, max_chars):
            meta = {
                **base_meta,
                "chunk_index": chunk_index,
            }
            first = chunk.split("\n", 1)[0].strip()
            if first.startswith("#"):
                meta["section_heading"] = first.lstrip("#").strip()[:300]
            nodes.append(TextNode(text=chunk, metadata=meta))
            chunk_index += 1

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=False,
    )
    return len(nodes)

def _strip_document_analysis(text: str) -> str:
    return _DOCUMENT_ANALYSIS_RE.sub("", text).strip()

def _split_by_markdown_headings(text: str) -> List[str]:
    """One chunk per heading-run: from `^#+ ` through the line before the next `^#+ `."""
    text = text.strip()
    if not text:
        return []
    matches = list(_HEADING_START.finditer(text))
    if not matches:
        return [text]
    parts: List[str] = []
    if matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            parts.append(pre)
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        if chunk:
            parts.append(chunk)
    return parts

def _greedy_pack_strings(parts: List[str], max_chars: int) -> List[str]:
    """Concatenate consecutive parts up to max_chars (joined with blank line)."""
    out: List[str] = []
    buf: List[str] = []
    size = 0
    for p in parts:
        p = p.strip()
        if not p:
            continue
        add = len(p) if not buf else len(p) + 2
        if size + add <= max_chars:
            buf.append(p)
            size += add
            continue
        if buf:
            out.append("\n\n".join(buf))
        if len(p) > max_chars:
            out.extend(_hard_split_text(p, max_chars))
            buf = []
            size = 0
        else:
            buf = [p]
            size = len(p)
    if buf:
        out.append("\n\n".join(buf))
    return out

def _hard_split_text(text: str, max_chars: int) -> List[str]:
    """Last resort: lines or fixed-width slices when a block cannot be broken otherwise."""
    if len(text) <= max_chars:
        return [text]
    lines = text.split("\n")
    chunks: List[str] = []
    buf: List[str] = []
    size = 0
    for line in lines:
        add = len(line) if not buf else len(line) + 1
        if size + add <= max_chars:
            buf.append(line)
            size += add
            continue
        if buf:
            chunks.append("\n".join(buf))
            buf = []
            size = 0
        if len(line) <= max_chars:
            buf = [line]
            size = len(line)
        else:
            for i in range(0, len(line), max_chars):
                chunks.append(line[i : i + max_chars])
    if buf:
        chunks.append("\n".join(buf))
    return chunks

def _subsplit_large_chunk(chunk: str, max_chars: int) -> List[str]:
    """Break an oversized section using Record rows, then paragraphs, then hard split."""
    chunk = chunk.strip()
    if not chunk:
        return []
    if len(chunk) <= max_chars:
        return [chunk]

    # Multiple Record N: blocks — split, recurse each piece, then pack for embedding size.
    if _RECORD_LINE.search(chunk):
        raw = re.split(r"(?m)(?=^Record \d+:)", chunk)
        pieces = [p.strip() for p in raw if p.strip()]
        if len(pieces) > 1:
            expanded: List[str] = []
            for piece in pieces:
                expanded.extend(_subsplit_large_chunk(piece, max_chars))
            return _greedy_pack_strings(expanded, max_chars)
        # Single Record-only block still too large — fall through.

    paras = [p.strip() for p in chunk.split("\n\n") if p.strip()]
    if len(paras) > 1:
        expanded = []
        for p in paras:
            expanded.extend(_subsplit_large_chunk(p, max_chars))
        return _greedy_pack_strings(expanded, max_chars)

    return _hard_split_text(chunk, max_chars)

def _semantic_markdown_chunks(text: str, max_chunk_chars: int) -> List[str]:
    """
    Structure-first chunking for parsed OMs: headings, then Record rows, then paragraphs.
    ``max_chunk_chars`` caps embedding payload size; it is not a sliding sentence window.
    """
    text = _strip_document_analysis(text)
    if not text:
        return []

    sections = _split_by_markdown_headings(text)
    result: List[str] = []
    for section in sections:
        result.extend(_subsplit_large_chunk(section, max_chunk_chars))

    return [c for c in result if c.strip()]

