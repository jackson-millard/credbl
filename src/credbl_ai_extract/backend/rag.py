"""LlamaIndex + Qdrant retrieval and Gemini answering (context-only, no web tools).

Hybrid retrieval (dense + sparse BM25 in Qdrant) is the default for both ingestion and query.
Set ``CREDBL_QDRANT_HYBRID=0`` or ``CREDBL_RAG_HYBRID=0`` to opt into legacy dense-only behavior.
Dense-only collections cannot gain sparse vectors in place—use a new collection and reindex when
switching to hybrid.

Reranking uses LlamaIndex ``SentenceTransformerRerank`` (cross-encoder). ``CREDBL_RAG_TOP_K`` is
the number of chunks kept for context and API sources. When reranking is on, retrieval uses a
larger pool (``CREDBL_RAG_RETRIEVAL_CANDIDATES``, or ``max(CREDBL_RAG_TOP_K, 20)``) before trimming
to ``CREDBL_RAG_TOP_K``; similarity cutoff is skipped because scores come from the cross-encoder.

Conversation uses ``CondensePlusContextChatEngine`` with ``ChatMemoryBuffer`` so follow-ups are
condensed into standalone retrieval queries before Qdrant search.

``CREDBL_RAG_MAX_OUTPUT_TOKENS`` caps Gemini ``max_tokens`` so LlamaIndex's PromptHelper never
reserves more output budget than fits under ``CREDBL_RAG_CONTEXT_WINDOW`` (fixes negative
"available context size" during synthesis).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.indices.prompt_helper import PromptHelper
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

from credbl_ai_extract.backend.qdrant_document_chunks import (
    ensure_ingestion_payload_indexes,
    qdrant_client_from_env,
)
from credbl_ai_extract.backend.qdrant_vector_store_factory import (
    build_qdrant_vector_store,
    qdrant_hybrid_enabled,
)
from credbl_ai_extract.backend.metadata_ingestion import normalize_property_address


logger = logging.getLogger(__name__)

# Prompt for CompactAndRefine QA step: system-side template uses {context_str}; final user turn uses
# {query_str} (see llama_index.core.chat_engine.utils.get_prefix_messages_with_context).
STRICT_CONTEXT_PROMPT = (
    "You are a helpful assistant. Context from indexed documents is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Rules:\n"
    "- Answer using ONLY the context above. Do not use the web, browsing, or outside knowledge.\n"
    "- If the context does not contain enough information, say you cannot answer from the "
    "indexed documents and briefly say what is missing.\n"
    "- Each context block starts with a bracketed source tag like [filename.pdf p.3], "
    "[filename.pdf pp.2-4], or [Chunk 2]. Base factual claims on those tagged blocks only.\n"
    "- When you cite a fact, put a numbered reference in the prose: (1), (2), (3), … numbering "
    "in order of first use. Do not paste the full bracketed tag inline after each fact.\n"
    "- After the main answer, add a blank line, then a \"Sources:\" section. Each line is "
    "(n) followed by the exact bracketed tag from the context header for that citation "
    "(same filename and page or chunk as in the context). If one sentence cites the same "
    "document on consecutive pages, you may merge them as [file.pdf p.4-5] on one sources line.\n"
    "- For key facts (numbers, dates, limits, obligations), include a short quote in the prose "
    "and the matching (n) reference.\n"
    "- Do not invent facts, numbers, dates, or names that are not present in the context.\n"
    "- Be concise.\n"
)

STRICT_CONTEXT_REFINE_PROMPT = (
    "The following is context from indexed documents:\n"
    "{context_msg}\n\n"
    "Existing answer:\n"
    "{existing_answer}\n\n"
    "Refine the existing answer using ONLY the context above. Do not add outside knowledge.\n"
    "Preserve numbered references (1), (2), … and the \"Sources:\" section format when still "
    "supported by the context. If the context does not improve the answer, repeat the existing "
    "answer.\n"
)

CONDENSE_PROMPT = (
    "Rewrite the latest user question into one standalone retrieval query for semantic search.\n"
    "Use only information explicitly present in the conversation. Do not answer.\n"
    "Keep it short and include concrete entities, property, and document terms when available.\n"
    "Return only the rewritten retrieval query.\n\n"
    "Chat History:\n"
    "{chat_history}\n"
    "Latest user question: {question}\n"
    "Standalone retrieval query:"
)

EMPTY_CONTEXT_ANSWER = (
    "I cannot answer from the indexed documents yet. "
    "No relevant chunks were retrieved. If this file was just uploaded, indexing may still be in progress."
)

_SETTINGS_FP: tuple[Any, ...] | None = None


def _configure_settings() -> None:
    """Idempotently set global LlamaIndex Settings (LLM + embeddings)."""
    global _SETTINGS_FP
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    model = os.getenv("GEMINI_CHAT_MODEL", "models/gemini-2.5-flash").strip()
    embed_model_name = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-2.5-flash").strip()
    temperature_raw = os.getenv("CREDBL_RAG_CHAT_TEMPERATURE", "").strip()
    context_window = _env_int("CREDBL_RAG_CONTEXT_WINDOW", 15000)
    max_output_cap = _env_int("CREDBL_RAG_MAX_OUTPUT_TOKENS", 4096)
    # Leave headroom for CondensePlusContext + long STRICT_* prompts in PromptHelper math.
    input_headroom = max(3072, context_window // 4)
    max_output = max(256, min(max_output_cap, context_window - input_headroom))
    fp = (api_key, model, embed_model_name, temperature_raw, context_window, max_output_cap)
    if _SETTINGS_FP == fp:
        return

    llm_kwargs: Dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "built_in_tool": None,
        # Align with CREDBL_RAG_CONTEXT_WINDOW so PromptHelper never reserves more output
        # tokens than fit under our cap (avoids "available context size" negative).
        "context_window": context_window,
        "max_tokens": max_output,
    }
    if temperature_raw:
        llm_kwargs["temperature"] = float(temperature_raw)
    Settings.llm = GoogleGenAI(**llm_kwargs)
    Settings.embed_model = GoogleGenAIEmbedding(model_name=embed_model_name, api_key=api_key)
    # Replacing the LLM does not clear LlamaIndex's cached PromptHelper; rebuild so
    # context_window / num_output match the new GoogleGenAI metadata.
    Settings.prompt_helper = PromptHelper.from_llm_metadata(Settings.llm.metadata)
    Settings.context_window = context_window
    Settings.num_output = max_output
    _SETTINGS_FP = fp


def answer_from_qdrant(
    prompt: str,
    org_id: str,
    history: List[BaseMessage],
    *,
    property_ids: List[str] | None = None,
    property_id: str | None = None,
    property_address: str | None = None,
) -> Dict[str, Any]:
    """
    Retrieve context from Qdrant via LlamaIndex, then answer with Gemini using only that context.
    ``history`` is prior turns only (not including ``prompt``); ``org_id`` must match Qdrant metadata.
    """
    clean = prompt.strip()
    if not clean:
        logger.info("RAG skipped empty query.")
        return {"answer": "", "sources": []}

    stage = "configure"
    try:
        _configure_settings()
        stage = "scope"

        scope_property_ids, scope_property_address = _resolve_property_scope(
            clean,
            history,
            [p.strip() for p in (property_ids or []) if p.strip()],
            (property_id or "").strip() or None,
            (property_address or "").strip() or None,
        )

        sorted_property_ids = sorted({p.strip() for p in (scope_property_ids or []) if p.strip()})
        ids_csv = ",".join(sorted_property_ids)

        logger.info(
            "RAG query start org=%s prompt_chars=%d history_turns_cap=%d "
            "property_ids=%s property_address=%s",
            org_id,
            len(clean),
            min(len(history or []), MAX_HISTORY_TURNS),
            ",".join(sorted_property_ids) or "-",
            scope_property_address or "-",
        )

        stage = "chat_engine"
        retriever = _FilteredHybridRetriever(
            org_id=org_id,
            property_ids_csv=ids_csv,
            property_id="",
            property_address=scope_property_address or "",
        )

        postprocessors: List[BaseNodePostprocessor] = []
        if _rag_rerank_requested():
            try:
                top_n = _context_top_k()
                model = os.getenv(
                    "CREDBL_RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
                ).strip()
                device_key = os.getenv("CREDBL_RAG_RERANK_DEVICE", "").strip()
                postprocessors.append(_cached_reranker(top_n, model, device_key))
            except ImportError as exc:
                logger.warning(
                    "RAG rerank skipped; install optional deps (pip install -e '.[worker]'): %s",
                    exc,
                )
        postprocessors.append(_CitationContextPostprocessor())

        memory_token_limit = int(getattr(Settings, "context_window", 20000) or 20000)
        memory = ChatMemoryBuffer.from_defaults(
            token_limit=max(1, memory_token_limit),
            chat_history=_to_llama_messages(history),
        )

        chat_engine = CondensePlusContextChatEngine.from_defaults(
            retriever=retriever,
            llm=Settings.llm,
            memory=memory,
            context_prompt=STRICT_CONTEXT_PROMPT,
            context_refine_prompt=STRICT_CONTEXT_REFINE_PROMPT,
            condense_prompt=CONDENSE_PROMPT,
            node_postprocessors=postprocessors,
            verbose=False,
        )

        stage = "llm_completion"
        response = chat_engine.chat(clean)

        source_nodes = response.source_nodes or []
        if not source_nodes:
            logger.info("RAG query has zero source nodes org=%s after filtering", org_id)
            return {"answer": EMPTY_CONTEXT_ANSWER, "sources": []}

        sources: List[Dict[str, Any]] = []
        for ns in source_nodes:
            meta = _node_metadata(ns)
            original = meta.pop("_credbl_original_text", None)
            text = original if original is not None else _node_text(ns)
            sources.append(
                {
                    "text": text,
                    "score": getattr(ns, "score", None),
                    "metadata": _normalize_source_metadata(meta),
                }
            )

        source_scope_summary = [
            {
                "property_id": str(s.get("metadata", {}).get("property_id") or "-"),
                "property_address": str(s.get("metadata", {}).get("property_address") or "-"),
                "object_id": str(s.get("metadata", {}).get("object_id") or "-"),
                "is_table": bool(s.get("metadata", {}).get("is_table")),
                "has_table_df": bool(s.get("metadata", {}).get("table_df")),
                "used_table_text_fallback": _table_text_fallback_used(ns),
            }
            for s, ns in zip(sources[:5], source_nodes[:5])
        ]
        logger.info(
            "RAG retrieved source scope org=%s requested_property_ids=%s requested_property_address=%s sample=%s",
            org_id,
            ",".join(sorted_property_ids) or "-",
            scope_property_address or "-",
            source_scope_summary,
        )

        answer = str(getattr(response, "response", "") or "").strip()
        if not answer:
            answer = EMPTY_CONTEXT_ANSWER

        logger.info(
            "RAG query done org=%s source_nodes=%d answer_chars=%d",
            org_id,
            len(sources),
            len(answer),
        )
        return {"answer": answer, "sources": sources}
    except Exception:
        logger.exception(
            "RAG pipeline failure stage=%s org=%s",
            stage,
            org_id,
        )
        raise


def clear_rag_cache() -> None:
    """Drop cached clients (e.g. after env change in tests)."""
    global _SETTINGS_FP
    _SETTINGS_FP = None
    _cached_vector_index.cache_clear()
    _cached_retriever.cache_clear()
    _cached_reranker.cache_clear()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _rag_hybrid_requested() -> bool:
    """True if query-time hybrid fusion is requested (default on; supports legacy *_ENABLED alias)."""
    raw_h = os.getenv("CREDBL_RAG_HYBRID")
    raw_e = os.getenv("CREDBL_RAG_HYBRID_ENABLED")
    if raw_h is not None and raw_h.strip():
        return raw_h.strip().lower() in {"1", "true", "yes", "on"}
    if raw_e is not None and raw_e.strip():
        return raw_e.strip().lower() in {"1", "true", "yes", "on"}
    return True


def _rag_rerank_requested() -> bool:
    """True if cross-encoder reranking is requested (supports legacy *_ENABLED alias)."""
    return _env_bool("CREDBL_RAG_RERANK", default=False) or _env_bool(
        "CREDBL_RAG_RERANK_ENABLED", default=False
    )


MAX_HISTORY_TURNS = _env_int("CREDBL_RAG_MAX_HISTORY_TURNS", 16)


def _context_top_k() -> int:
    """Chunks kept for LLM context, citation postprocessor, and API ``sources``."""
    return max(1, _env_int("CREDBL_RAG_TOP_K", 5))


def _retrieval_similarity_top_k() -> int:
    top_k = _context_top_k()
    if _rag_rerank_requested():
        candidates_raw = os.getenv("CREDBL_RAG_RETRIEVAL_CANDIDATES", "").strip()
        if candidates_raw:
            return max(1, int(candidates_raw))
        return max(top_k, 20)
    return top_k


def _rag_hybrid_query_mode() -> VectorStoreQueryMode:
    if _rag_hybrid_requested() and qdrant_hybrid_enabled():
        return VectorStoreQueryMode.HYBRID
    if _rag_hybrid_requested() and not qdrant_hybrid_enabled():
        logger.warning(
            "RAG hybrid is on but CREDBL_QDRANT_HYBRID disables ingest hybrid; using dense-only retrieval."
        )
    return VectorStoreQueryMode.DEFAULT


def _hybrid_alpha_or_none() -> float | None:
    raw = os.getenv("CREDBL_RAG_HYBRID_ALPHA", "").strip()
    if not raw:
        return None
    return float(raw)


def _retriever_scope() -> tuple[Any, ...]:
    """Env fingerprint for :func:`_cached_retriever` (change any of these => new retriever)."""
    alpha_raw = os.getenv("CREDBL_RAG_HYBRID_ALPHA", "").strip()
    return (
        qdrant_hybrid_enabled(),
        _rag_hybrid_requested(),
        _retrieval_similarity_top_k(),
        _env_int("CREDBL_RAG_SPARSE_TOP_K", 12),
        alpha_raw,
        _rag_rerank_requested(),
    )


def _metadata_filters_for_scope(
    org_id: str,
    *,
    property_ids: List[str] | None = None,
    property_id: str | None = None,
    property_address: str | None = None,
) -> MetadataFilters:
    filters: List[MetadataFilter] = [
        MetadataFilter(key="org_id", operator=FilterOperator.EQ, value=org_id),
    ]
    if property_ids:
        filters.append(
            MetadataFilter(key="property_id", operator=FilterOperator.IN, value=property_ids)
        )
    elif property_id:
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
        ",".join(property_ids or []) or property_id or "-",
        property_address or "-",
        [f.key for f in built.filters],
    )
    return built


@lru_cache(maxsize=1)
def _cached_vector_index() -> VectorStoreIndex:
    _configure_settings()
    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise RuntimeError("Missing CREDBL_VECTORDB_COLLECTION.")

    logger.info("Building RAG vector index (collection=%s, one-time per process).", collection)
    qdrant = qdrant_client_from_env()
    ensure_ingestion_payload_indexes(qdrant, collection)
    vector_store = build_qdrant_vector_store(qdrant, collection)
    return VectorStoreIndex.from_vector_store(vector_store)


def _vector_retriever_for_mode(
    org_id: str,
    property_ids_csv: str,
    property_id: str,
    property_address: str,
    query_mode: VectorStoreQueryMode,
) -> VectorIndexRetriever:
    """Build a retriever (uncached) for the given Qdrant query mode."""
    index = _cached_vector_index()
    similarity_top_k = _retrieval_similarity_top_k()
    property_ids = [v for v in property_ids_csv.split(",") if v]
    filters = _metadata_filters_for_scope(
        org_id,
        property_ids=property_ids or None,
        property_id=property_id or None,
        property_address=property_address or None,
    )
    kwargs: Dict[str, Any] = dict(
        index=index,
        similarity_top_k=similarity_top_k,
        filters=filters,
        vector_store_query_mode=query_mode,
    )
    if query_mode == VectorStoreQueryMode.HYBRID:
        kwargs["sparse_top_k"] = _env_int("CREDBL_RAG_SPARSE_TOP_K", 12)
        alpha = _hybrid_alpha_or_none()
        if alpha is not None:
            kwargs["alpha"] = alpha
    logger.info(
        "VectorIndexRetriever query_mode=%s similarity_top_k=%s sparse_top_k=%s",
        query_mode.value,
        similarity_top_k,
        kwargs.get("sparse_top_k", "-"),
    )
    return VectorIndexRetriever(**kwargs)


@lru_cache(maxsize=8)
def _cached_reranker(top_n: int, model: str, device_key: str) -> SentenceTransformerRerank:
    kwargs: Dict[str, Any] = {
        "top_n": top_n,
        "model": model,
        "trust_remote_code": True,
    }
    if device_key:
        kwargs["device"] = device_key
    return SentenceTransformerRerank(**kwargs)


@lru_cache(maxsize=256)
def _cached_retriever(
    scope: tuple[Any, ...],
    org_id: str,
    property_ids_csv: str = "",
    property_id: str = "",
    property_address: str = "",
) -> VectorIndexRetriever:
    _ = scope  # cache key only; retriever built from current env via helpers in this function
    logger.info(
        "Building VectorIndexRetriever for org_id=%s property_ids=%s property_id=%s property_address=%s",
        org_id,
        property_ids_csv or "-",
        property_id or "-",
        property_address or "-",
    )
    return _vector_retriever_for_mode(
        org_id,
        property_ids_csv,
        property_id,
        property_address,
        _rag_hybrid_query_mode(),
    )


class _FilteredHybridRetriever(BaseRetriever):
    """Delegates to hybrid VectorIndexRetriever; falls back to dense-only once on failure."""

    def __init__(
        self,
        *,
        org_id: str,
        property_ids_csv: str,
        property_id: str,
        property_address: str,
    ) -> None:
        super().__init__()
        self._org_id = org_id
        self._property_ids_csv = property_ids_csv
        self._property_id = property_id
        self._property_address = property_address
        self._inner = _vector_retriever_for_mode(
            org_id,
            property_ids_csv,
            property_id,
            property_address,
            _rag_hybrid_query_mode(),
        )
        self._hybrid_fallback_available = _rag_hybrid_query_mode() == VectorStoreQueryMode.HYBRID

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        try:
            return self._inner.retrieve(query_bundle)
        except Exception as exc:
            if self._hybrid_fallback_available:
                logger.warning(
                    "Hybrid RAG retrieval failed (%s); retrying with dense-only vectors. "
                    "Reindex with hybrid enabled or set CREDBL_RAG_HYBRID=0.",
                    exc,
                    exc_info=True,
                )
                self._inner = _vector_retriever_for_mode(
                    self._org_id,
                    self._property_ids_csv,
                    self._property_id,
                    self._property_address,
                    VectorStoreQueryMode.DEFAULT,
                )
                self._hybrid_fallback_available = False
                return self._inner.retrieve(query_bundle)
            raise


def _to_llama_messages(history: List[BaseMessage]) -> List[ChatMessage]:
    out: List[ChatMessage] = []
    for msg in (history or [])[-MAX_HISTORY_TURNS:]:
        content = str(msg.content).strip()
        if not content:
            continue
        if isinstance(msg, HumanMessage):
            role = MessageRole.USER
        elif isinstance(msg, AIMessage):
            role = MessageRole.ASSISTANT
        else:
            role = MessageRole.USER
        out.append(ChatMessage(role=role, content=content))
    return out


def _filter_retrieved_nodes(
    nodes: List[Any],
    *,
    apply_similarity_cutoff: bool = True,
    max_chunks_override: int | None = None,
) -> List[Any]:
    cutoff = float(os.getenv("CREDBL_RAG_SIMILARITY_CUTOFF", "0.65"))
    dedupe = _env_bool("CREDBL_RAG_DEDUPE", default=True)
    default_max = _context_top_k()
    max_chunks = max_chunks_override if max_chunks_override is not None else default_max
    seen: set[str] = set()
    filtered: List[Any] = []

    for node_with_score in nodes:
        score = getattr(node_with_score, "score", None)
        if apply_similarity_cutoff and score is not None and score < cutoff:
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


class _CitationContextPostprocessor(BaseNodePostprocessor):
    """Rerank-aware filtering, dedupe, max chunks; prepend citation header lines into node text."""

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        use_rerank = _rag_rerank_requested()
        max_override = _context_top_k() if use_rerank else None
        filtered = _filter_retrieved_nodes(
            nodes,
            apply_similarity_cutoff=not use_rerank,
            max_chunks_override=max_override,
        )
        out: List[NodeWithScore] = []
        for idx, node_with_score in enumerate(filtered, start=1):
            metadata = _node_metadata(node_with_score)
            original_text = _node_text(node_with_score)
            node = node_with_score.node
            meta = dict(node.metadata or {})
            meta["_credbl_original_text"] = original_text
            node.metadata = meta

            title = metadata.get("section_title")
            table_title = metadata.get("table_title")
            header_parts = [_citation_tag(metadata, chunk_index=idx)]
            if title:
                header_parts.append(str(title))
            if table_title:
                table_title_str = str(table_title).strip()
                section_str = str(title).strip() if title else ""
                if table_title_str and table_title_str != section_str:
                    header_parts.append(table_title_str)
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
            header = " | ".join(header_parts)
            body = original_text.strip()
            node.text = f"{header}\n{body}"
            out.append(node_with_score)
        return out


def _resolve_property_scope(
    prompt: str,
    chat_history: List[BaseMessage],
    explicit_property_ids: List[str] | None,
    explicit_property_id: str | None,
    explicit_property_address: str | None,
) -> Tuple[List[str] | None, str | None]:
    _ = (prompt, chat_history)
    if explicit_property_ids:
        resolved_ids = sorted({p.strip() for p in explicit_property_ids if p.strip()})
        logger.info(
            "RAG property scope resolved source=explicit_property_ids value=%s",
            ",".join(resolved_ids) or "-",
        )
        return resolved_ids, None
    if explicit_property_id:
        resolved = explicit_property_id.strip()
        logger.info("RAG property scope resolved source=explicit_property_id value=%s", resolved or "-")
        return [resolved], None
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


def _citation_display_name_raw(metadata: Dict[str, Any]) -> str:
    upload = str(metadata.get("upload_file_name") or "").strip()
    if upload and not _is_hash_storage_filename(upload):
        return upload
    for key in ("source_file", "key"):
        raw = str(metadata.get(key) or "").strip()
        if raw:
            candidate = os.path.basename(raw.replace("\\", "/"))
            if candidate and not _is_hash_storage_filename(candidate):
                return candidate
    oid = str(metadata.get("object_id") or "").strip()
    if oid.startswith("s3://"):
        path = oid.split("/", 3)[-1] if oid.count("/") >= 3 else oid
        candidate = os.path.basename(path.replace("\\", "/"))
        if candidate and not _is_hash_storage_filename(candidate):
            return candidate
    return ""


_CITATION_DISPLAY_SANITIZE_RE = re.compile(r"[\r\n\]]+")
_HASH_STORAGE_OBJECT_NAME_RE = re.compile(
    r"^[a-f0-9]{64}\.(?:pdf|doc|docx|csv)$",
    re.IGNORECASE,
)


def _is_hash_storage_filename(name: str) -> bool:
    value = (name or "").strip()
    return bool(_HASH_STORAGE_OBJECT_NAME_RE.fullmatch(value))


def _sanitize_citation_display(name: str, *, max_len: int = 200) -> str:
    text = _CITATION_DISPLAY_SANITIZE_RE.sub(" ", (name or "").strip())
    text = " ".join(text.split())
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text or "Document"


def _coerce_page_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _citation_tag(metadata: Dict[str, Any], *, chunk_index: int) -> str:
    display = _sanitize_citation_display(_citation_display_name_raw(metadata))
    pn = _coerce_page_int(metadata.get("page_number"))
    ps = _coerce_page_int(metadata.get("page_start"))
    pe = _coerce_page_int(metadata.get("page_end"))
    page_part: str | None = None
    if pn is not None:
        page_part = f"p.{pn}"
    elif ps is not None and pe is not None and pe > ps:
        page_part = f"pp.{ps}-{pe}"
    elif ps is not None:
        page_part = f"p.{ps}"
    if display != "Document" and page_part:
        return f"[{display} {page_part}]"
    return f"[Chunk {chunk_index}]"


def _normalize_source_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(metadata)
    source_file = (
        str(normalized.get("source_file") or "").strip()
        or str(normalized.get("key") or "").strip()
        or str(normalized.get("object_id") or "").strip()
    )
    if source_file:
        normalized["citation_source_file"] = source_file

    display = _citation_display_name_raw(normalized)
    if display:
        normalized["citation_display_name"] = display

    page_number = normalized.get("page_number")
    page_start = normalized.get("page_start")
    page_end = normalized.get("page_end")
    if page_number is not None:
        normalized["citation_page_start"] = page_number
        normalized["citation_page_end"] = page_number
    else:
        if page_start is not None:
            normalized["citation_page_start"] = page_start
        if page_end is not None:
            normalized["citation_page_end"] = page_end
    return normalized


