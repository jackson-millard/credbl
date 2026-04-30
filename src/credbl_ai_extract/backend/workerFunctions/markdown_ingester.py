from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import List

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.node_parser import MarkdownElementNodeParser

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

_NODE_PARSER = MarkdownElementNodeParser(
    num_workers=8,
    llm=build_chat_llm(),
)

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
    """Split markdown with LlamaIndex ``HierarchicalNodeParser`` (leaf nodes only), attach OM metadata."""
    
    final_nodes: List[BaseNode] = []
    chunk_index = 0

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
        parsed = _NODE_PARSER.get_nodes_from_documents([clean])

        for node in parsed:
            first = node.text.split("\n", 1)[0].strip()
            section_title = first.lstrip("#").strip()[:300] if first.startswith("#") else None
            meta = {
                **base_meta,
                **dict(node.metadata or {}),
                "chunk_index": chunk_index,
                "chunk_id": f"{document_metadata.property_id}:{chunk_index}",
                "section_type": "other",
                "section_title": section_title,
                "section_hierarchy": section_title,
                "table_summary": node.metadata.get("table_summary"), # Vital for RAG
                "is_table": "table_summary" in node.metadata,
                "chunk_ingested_at": chunk_ingested_at,
            }
            if len(node.text) > doc_type.chunk_size and not meta["is_table"]:
                # Use a simple splitter for the overflow
                sub_parser = SentenceSplitter(chunk_size=doc_type.chunk_size // 4)
                sub_nodes = sub_parser.get_nodes_from_documents([Document(text=node.text)])
                for sn in sub_nodes:
                    sn.metadata.update(meta)  # Merge your custom metadata into the existing node
                    final_nodes.append(sn)
                    chunk_index += 1
            else:
                node.metadata.update(meta)  # Merge your custom metadata into the existing node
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