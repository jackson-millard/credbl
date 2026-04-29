"""LlamaIndex + Qdrant retrieval and Gemini answering (context-only, no web tools)."""

from __future__ import annotations

import contextvars
import hashlib
import logging
import os
from functools import lru_cache
from typing import Any, Dict, List, Tuple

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
from credbl_ai_extract.backend.metadata_ingestion import normalize_property_address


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
    *,
    property_id: str | None = None,
    property_address: str | None = None,
) -> Dict[str, Any]:
    """
    Retrieve context from Qdrant via LlamaIndex, then answer with Gemini using only that context.
    ``history`` is prior turns only (not including ``prompt``); ``org_id`` must match Qdrant metadata.
    """
    token = rag_org_id.set(org_id)
    try:
        return _run_query_with_history(
            {
                "prompt": prompt.strip(),
                "history": history,
                "property_id": (property_id or "").strip() or None,
                "property_address": (property_address or "").strip() or None,
            }
        )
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


def _metadata_filters_for_scope(
    org_id: str,
    *,
    property_id: str | None = None,
    property_address: str | None = None,
) -> MetadataFilters:
    filters: List[MetadataFilter] = [
        MetadataFilter(key="org_id", operator=FilterOperator.EQ, value=org_id),
    ]
    if property_id:
        filters.append(MetadataFilter(key="property_id", operator=FilterOperator.EQ, value=property_id))
    elif property_address:
        filters.append(
            MetadataFilter(
                key="property_address",
                operator=FilterOperator.EQ,
                value=normalize_property_address(property_address),
            )
        )
    built = MetadataFilters(filters=filters)
    logger.info(
        "RAG metadata filters built org=%s property_id=%s property_address=%s filter_keys=%s",
        org_id,
        property_id or "-",
        property_address or "-",
        [f.key for f in built.filters],
    )
    return built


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


@lru_cache(maxsize=256)
def _cached_retriever(
    org_id: str,
    property_id: str = "",
    property_address: str = "",
) -> VectorIndexRetriever:
    logger.info(
        "Building VectorIndexRetriever for org_id=%s property_id=%s property_address=%s",
        org_id,
        property_id or "-",
        property_address or "-",
    )
    index = _cached_vector_index()
    top_k = _env_int("CREDBL_RAG_TOP_K", 5)
    return VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
        filters=_metadata_filters_for_scope(
            org_id,
            property_id=property_id or None,
            property_address=property_address or None,
        ),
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


def _resolve_property_scope(
    prompt: str,
    chat_history: List[BaseMessage],
    explicit_property_id: str | None,
    explicit_property_address: str | None,
) -> Tuple[str | None, str | None]:
    _ = (prompt, chat_history)
    if explicit_property_id:
        resolved = explicit_property_id.strip()
        logger.info("RAG property scope resolved source=explicit_property_id value=%s", resolved or "-")
        return resolved, None
    if explicit_property_address:
        resolved = normalize_property_address(explicit_property_address)
        logger.info(
            "RAG property scope resolved source=explicit_property_address value=%s",
            resolved or "-",
        )
        return None, resolved
    logger.info("RAG property scope resolved source=none value=-")
    return None, None


def _node_text(node_with_score: Any) -> str:
    node = getattr(node_with_score, "node", None)
    if node is None:
        return ""
    getter = getattr(node, "get_content", None)
    base_text = str(getter() or "") if callable(getter) else str(getattr(node, "text", "") or "")
    metadata = getattr(node, "metadata", None) or {}
    if not bool(metadata.get("is_table")):
        return base_text

    summary = str(metadata.get("table_summary") or "").strip()
    table_df = metadata.get("table_df")
    table_df_text = str(table_df).strip() if table_df is not None else ""
    fallback_data_text = ""
    if not table_df_text and base_text.strip():
        base_compact = " ".join(base_text.split())
        summary_compact = " ".join(summary.split())
        if base_compact and base_compact != summary_compact:
            fallback_data_text = base_text.strip()

    parts: List[str] = []
    base_stripped = base_text.strip()
    if base_stripped and not fallback_data_text:
        parts.append(base_stripped)
    if summary and summary not in base_stripped:
        parts.append(f"Table summary:\n{summary}")
    if table_df_text:
        parts.append(f"Table data:\n{table_df_text}")
    elif fallback_data_text:
        parts.append(f"Table data:\n{fallback_data_text}")
    return "\n\n".join(parts)


def _table_text_fallback_used(node_with_score: Any) -> bool:
    metadata = _node_metadata(node_with_score)
    if not bool(metadata.get("is_table")):
        return False
    if metadata.get("table_df") is not None and str(metadata.get("table_df")).strip():
        return False
    text = _node_text(node_with_score).strip()
    return "Table data:\n" in text


def _node_metadata(node_with_score: Any) -> Dict[str, Any]:
    node = getattr(node_with_score, "node", None)
    metadata = getattr(node, "metadata", None) if node is not None else None
    return dict(metadata) if metadata else {}


def _filter_nodes(nodes: List[Any]) -> List[Any]:
    cutoff = float(os.getenv("CREDBL_RAG_SIMILARITY_CUTOFF", "0.65"))
    dedupe = _env_bool("CREDBL_RAG_DEDUPE", default=True)
    max_chunks = _env_int("CREDBL_RAG_MAX_CONTEXT_CHUNKS", _env_int("CREDBL_RAG_TOP_K", 5))
    seen: set[str] = set()
    filtered: List[Any] = []

    for node_with_score in nodes:
        score = getattr(node_with_score, "score", None)
        if score is not None and score < cutoff:
            continue
        text = _node_text(node_with_score).strip()
        if not text:
            continue
        if dedupe:
            sig = hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()
            if sig in seen:
                continue
            seen.add(sig)
        filtered.append(node_with_score)
        if max_chunks > 0 and len(filtered) >= max_chunks:
            break
    return filtered


def _retrieve_nodes_for_queries(
    org_id: str,
    retrieval_queries: List[str],
    *,
    property_id: str | None = None,
    property_address: str | None = None,
) -> List[Any]:
    retriever = _cached_retriever(
        org_id,
        property_id=property_id or "",
        property_address=property_address or "",
    )
    retrieved: List[Any] = []
    for query in retrieval_queries:
        logger.info(
            "RAG retrieval dispatch org=%s property_id=%s property_address=%s query=%r",
            org_id,
            property_id or "-",
            property_address or "-",
            query,
        )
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
        for key in (
            "property_address",
            "city",
            "state",
            "zip",
            "market",
            "submarket",
            "owner",
        ):
            value = metadata.get(key)
            if value is None:
                continue
            value_str = str(value).strip()
            if value_str:
                header_parts.append(f"{key}={value_str}")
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
    scope_property_id, scope_property_address = _resolve_property_scope(
        prompt,
        chat_history,
        str(payload.get("property_id") or "").strip() or None,
        str(payload.get("property_address") or "").strip() or None,
    )

    logger.info(
        "RAG query start org=%s prompt_chars=%d retrieval_queries=%d history_turns_cap=%d property_id=%s property_address=%s",
        oid,
        len(prompt),
        len(retrieval_queries),
        min(len(chat_history or []), MAX_HISTORY_TURNS),
        scope_property_id or "-",
        scope_property_address or "-",
    )
    nodes = _retrieve_nodes_for_queries(
        oid,
        retrieval_queries,
        property_id=scope_property_id,
        property_address=scope_property_address,
    )

    sources: List[Dict[str, Any]] = []
    for ns in nodes:
        sources.append(
            {
                "text": _node_text(ns),
                "score": getattr(ns, "score", None),
                "metadata": _node_metadata(ns),
            }
        )
    # Log concise source scope summary for retrieval debugging.
    source_scope_summary = [
        {
            "property_id": str(s.get("metadata", {}).get("property_id") or "-"),
            "property_address": str(s.get("metadata", {}).get("property_address") or "-"),
            "object_id": str(s.get("metadata", {}).get("object_id") or "-"),
            "is_table": bool(s.get("metadata", {}).get("is_table")),
            "has_table_df": bool(s.get("metadata", {}).get("table_df")),
            "used_table_text_fallback": _table_text_fallback_used(ns),
        }
        for s, ns in zip(sources[:5], nodes[:5])
    ]
    logger.info(
        "RAG retrieved source scope org=%s requested_property_id=%s requested_property_address=%s sample=%s",
        oid,
        scope_property_id or "-",
        scope_property_address or "-",
        source_scope_summary,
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
