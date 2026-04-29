"""LlamaIndex + Qdrant retrieval and Gemini answering (context-only, no web tools)."""

from __future__ import annotations

import contextvars
import hashlib
import logging
import os
from functools import lru_cache
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from llama_index.core import PromptTemplate, VectorStoreIndex
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.core.prompts.prompt_type import PromptType
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from credbl_ai_extract.backend.qdrant_document_chunks import (
    ensure_ingestion_payload_indexes,
    qdrant_client_from_env,
)


logger = logging.getLogger(__name__)

STRICT_CONTEXT_QA_TMPL = (
    "You are a helpful assistant. Context from indexed documents is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Rules:\n"
    "- Answer using ONLY the context above. Do not use the web, browsing, or outside knowledge.\n"
    "- If the context does not contain enough information, say you cannot answer from the "
    "indexed documents and briefly say what is missing.\n"
    "- Base factual claims on the numbered excerpts only.\n"
    "- For key facts (numbers, dates, limits, obligations), include a short quote or excerpt number.\n"
    "- Do not invent facts, numbers, dates, or names that are not present in the context.\n"
    "- Be concise.\n"
    "\n"
    "Query: {query_str}\n"
    "Answer: "
)

STRICT_CONTEXT_QA_PROMPT = PromptTemplate(
    STRICT_CONTEXT_QA_TMPL,
    prompt_type=PromptType.QUESTION_ANSWER,
)

MAX_HISTORY_TURNS = 8
EMPTY_CONTEXT_ANSWER = (
    "I cannot answer from the indexed documents yet. "
    "No relevant chunks were retrieved. If this file was just uploaded, indexing may still be in progress."
)
RETRIEVAL_CONDENSE_TMPL = (
    "Rewrite the latest user question into one standalone retrieval query for semantic search.\n"
    "Use only information explicitly present in the conversation. Do not answer.\n"
    "Keep it short and include concrete entities, property, and document terms when available.\n"
    "Return only the rewritten retrieval query.\n"
    "\n"
    "{history_str}\n"
    "Current user question: {prompt}\n"
    "Standalone retrieval query:"
)

rag_org_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("rag_org_id", default=None)


def answer_from_qdrant(
    prompt: str,
    org_id: str,
    history: List[BaseMessage],
) -> Dict[str, Any]:
    """
    Retrieve context from Qdrant via LlamaIndex, then answer with Gemini using only that context.
    ``history`` is prior turns only (not including ``prompt``); ``org_id`` must match Qdrant metadata.
    """
    token = rag_org_id.set(org_id)
    try:
        return _run_query_with_history({"prompt": prompt.strip(), "history": history})
    finally:
        rag_org_id.reset(token)


def clear_rag_cache() -> None:
    """Drop cached clients (e.g. after env change in tests)."""
    _cached_vector_index.cache_clear()
    _cached_retriever.cache_clear()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _build_embed_model() -> GoogleGenAIEmbedding:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    model_name = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-2.5-flash").strip()
    return GoogleGenAIEmbedding(model_name=model_name, api_key=api_key)


def _build_chat_llm() -> GoogleGenAI:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    model = os.getenv("GEMINI_CHAT_MODEL", "models/gemini-2.5-flash").strip()
    temperature_raw = os.getenv("CREDBL_RAG_CHAT_TEMPERATURE", "").strip()
    kwargs: Dict[str, Any] = {"model": model, "api_key": api_key, "built_in_tool": None}
    if temperature_raw:
        kwargs["temperature"] = float(temperature_raw)
    # No built_in_tool => no Google Search / URL grounding; model only sees our prompt + context.
    return GoogleGenAI(**kwargs)


def _metadata_filters_for_org(org_id: str) -> MetadataFilters:
    return MetadataFilters(
        filters=[
            MetadataFilter(key="org_id", operator=FilterOperator.EQ, value=org_id),
        ]
    )


@lru_cache(maxsize=1)
def _cached_vector_index() -> VectorStoreIndex:
    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise RuntimeError("Missing CREDBL_VECTORDB_COLLECTION.")

    logger.info("Building RAG vector index (collection=%s, one-time per process).", collection)
    qdrant = qdrant_client_from_env()
    ensure_ingestion_payload_indexes(qdrant, collection)
    vector_store = QdrantVectorStore(client=qdrant, collection_name=collection)
    embed_model = _build_embed_model()
    return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)


@lru_cache(maxsize=128)
def _cached_retriever(org_id: str) -> VectorIndexRetriever:
    logger.info("Building VectorIndexRetriever for org_id=%s", org_id)
    index = _cached_vector_index()
    top_k = _env_int("CREDBL_RAG_TOP_K", 5)
    return VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
        filters=_metadata_filters_for_org(org_id),
    )


def _build_query_with_history(prompt: str, chat_history: List[BaseMessage] | None) -> str:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        return ""
    if not chat_history:
        return clean_prompt

    recent = chat_history[-MAX_HISTORY_TURNS:]
    lines: List[str] = ["Conversation history (oldest first):"]
    for msg in recent:
        content = str(msg.content).strip()
        if not content:
            continue
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {content}")
        else:
            lines.append(f"Message: {content}")
    lines.append("")
    lines.append(f"Current user question: {clean_prompt}")
    return "\n".join(lines).strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _completion_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return str(response).strip()


def _serialize_history(chat_history: List[BaseMessage]) -> str:
    recent = chat_history[-MAX_HISTORY_TURNS:]
    lines: List[str] = ["Conversation history (oldest first):"]
    for msg in recent:
        content = str(msg.content).strip()
        if not content:
            continue
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {content}")
        else:
            lines.append(f"Message: {content}")
    return "\n".join(lines)


def _condense_for_retrieval(prompt: str, chat_history: List[BaseMessage]) -> str:
    if not chat_history or not _env_bool("CREDBL_RAG_RETRIEVAL_CONDENSE", default=True):
        return prompt.strip()
    llm = _build_chat_llm()
    condense_prompt = RETRIEVAL_CONDENSE_TMPL.format(
        history_str=_serialize_history(chat_history),
        prompt=prompt.strip(),
    )
    try:
        condensed = _completion_text(llm.complete(condense_prompt)).strip()
    except Exception:  # pragma: no cover
        logger.exception("RAG retrieval condensation failed; falling back to raw prompt")
        return prompt.strip()
    return condensed or prompt.strip()


def _build_retrieval_queries(prompt: str, chat_history: List[BaseMessage]) -> List[str]:
    raw = prompt.strip()
    if not raw:
        return []
    queries: List[str] = [_condense_for_retrieval(raw, chat_history)]
    if _env_bool("CREDBL_RAG_DUAL_QUERY", default=False) and queries[0] != raw:
        queries.append(raw)
    return queries


def _node_text(node_with_score: Any) -> str:
    node = getattr(node_with_score, "node", None)
    if node is None:
        return ""
    getter = getattr(node, "get_content", None)
    if callable(getter):
        return str(getter() or "")
    return str(getattr(node, "text", "") or "")


def _node_metadata(node_with_score: Any) -> Dict[str, Any]:
    node = getattr(node_with_score, "node", None)
    metadata = getattr(node, "metadata", None) if node is not None else None
    return dict(metadata) if metadata else {}


def _filter_nodes(nodes: List[Any]) -> List[Any]:
    cutoff = float(os.getenv("CREDBL_RAG_SIMILARITY_CUTOFF", "0.65"))
    dedupe = _env_bool("CREDBL_RAG_DEDUPE", default=True)
    max_per_object_id = _env_int("CREDBL_RAG_MAX_PER_OBJECT_ID", 3)
    max_chunks = _env_int("CREDBL_RAG_MAX_CONTEXT_CHUNKS", _env_int("CREDBL_RAG_TOP_K", 5))
    object_counts: Dict[str, int] = {}
    seen: set[str] = set()
    filtered: List[Any] = []

    for node_with_score in nodes:
        score = getattr(node_with_score, "score", None)
        if score is not None and score < cutoff:
            continue
        text = _node_text(node_with_score).strip()
        if not text:
            continue
        metadata = _node_metadata(node_with_score)
        object_id = str(metadata.get("object_id") or "")
        if max_per_object_id > 0 and object_id:
            seen_count = object_counts.get(object_id, 0)
            if seen_count >= max_per_object_id:
                continue
            object_counts[object_id] = seen_count + 1
        if dedupe:
            sig = hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()
            if sig in seen:
                continue
            seen.add(sig)
        filtered.append(node_with_score)
        if max_chunks > 0 and len(filtered) >= max_chunks:
            break
    return filtered


def _retrieve_nodes_for_queries(org_id: str, retrieval_queries: List[str]) -> List[Any]:
    retriever = _cached_retriever(org_id)
    retrieved: List[Any] = []
    for query in retrieval_queries:
        try:
            retrieved.extend(retriever.retrieve(query))
        except Exception:  # pragma: no cover
            logger.exception("RAG retrieval failed for one query variant")
    return _filter_nodes(retrieved)


def _format_context_from_nodes(nodes: List[Any]) -> str:
    lines: List[str] = []
    for idx, node_with_score in enumerate(nodes, start=1):
        metadata = _node_metadata(node_with_score)
        object_id = metadata.get("object_id")
        title = metadata.get("section_title") or metadata.get("source_file")
        text = _node_text(node_with_score).strip()
        header_parts = [f"[{idx}]"]
        if title:
            header_parts.append(str(title))
        if object_id:
            header_parts.append(f"object_id={object_id}")
        lines.append(" | ".join(header_parts))
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip()


def _run_query_with_history(payload: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(payload.get("prompt") or "").strip()
    chat_history = payload.get("history") or []
    if not prompt:
        logger.info("RAG skipped empty query after history merge.")
        return {"answer": "", "sources": []}

    oid = rag_org_id.get()
    if not oid:
        raise RuntimeError("Missing RAG org scope (org_id).")

    retrieval_queries = _build_retrieval_queries(prompt, chat_history)
    answer_query_text = _build_query_with_history(prompt, chat_history)

    logger.info(
        "RAG query start org=%s prompt_chars=%d retrieval_queries=%d history_turns_cap=%d",
        oid,
        len(prompt),
        len(retrieval_queries),
        min(len(chat_history or []), MAX_HISTORY_TURNS),
    )
    nodes = _retrieve_nodes_for_queries(oid, retrieval_queries)

    sources: List[Dict[str, Any]] = []
    for ns in nodes:
        sources.append(
            {
                "text": _node_text(ns),
                "score": getattr(ns, "score", None),
                "metadata": _node_metadata(ns),
            }
        )
    if not nodes:
        logger.info("RAG query has zero source nodes org=%s after filtering", oid)
        return {"answer": EMPTY_CONTEXT_ANSWER, "sources": []}

    llm = _build_chat_llm()
    answer_prompt = STRICT_CONTEXT_QA_PROMPT.format(
        context_str=_format_context_from_nodes(nodes),
        query_str=answer_query_text,
    )
    answer = _completion_text(llm.complete(answer_prompt))

    logger.info(
        "RAG query done org=%s source_nodes=%d answer_chars=%d",
        oid,
        len(sources),
        len(answer),
    )
    return {
        "answer": answer,
        "sources": sources,
    }
