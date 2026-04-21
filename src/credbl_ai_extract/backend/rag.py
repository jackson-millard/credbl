"""LlamaIndex + Qdrant retrieval and Gemini answering (context-only, no web tools)."""

from __future__ import annotations

import contextvars
import logging
import os
from functools import lru_cache
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from llama_index.core import PromptTemplate, VectorStoreIndex
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.prompts.prompt_type import PromptType
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.exceptions import UnexpectedResponse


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
    "- Quote or paraphrase the context; be concise.\n"
    "\n"
    "Query: {query_str}\n"
    "Answer: "
)

STRICT_CONTEXT_QA_PROMPT = PromptTemplate(
    STRICT_CONTEXT_QA_TMPL,
    prompt_type=PromptType.QUESTION_ANSWER,
)

MAX_HISTORY_TURNS = 8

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
    _cached_query_engine.cache_clear()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _build_qdrant_client() -> QdrantClient:
    url = os.getenv("CREDBL_VECTORDB_URL", "http://localhost:6333").strip()
    if not url:
        raise RuntimeError("Missing CREDBL_VECTORDB_URL.")
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    kwargs: Dict[str, Any] = {"url": url}
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _ensure_org_id_payload_index(client: QdrantClient, collection_name: str) -> None:
    """
    Qdrant Cloud (and strict configs) require a keyword payload index on ``org_id`` for filtered
    vector search. Without it, queries that filter by org return HTTP 400.
    """
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="org_id",
            field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
        )
        logger.info(
            "Created Qdrant payload index on org_id (keyword) for collection %s",
            collection_name,
        )
    except UnexpectedResponse as exc:
        body = exc.content.decode("utf-8", errors="replace").lower()
        if exc.status_code in (400, 409) and (
            "already" in body
            or "duplicate" in body
            or "exist" in body and "index" in body
        ):
            return
        raise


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
    # No built_in_tool => no Google Search / URL grounding; model only sees our prompt + context.
    return GoogleGenAI(model=model, api_key=api_key, built_in_tool=None)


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
    qdrant = _build_qdrant_client()
    _ensure_org_id_payload_index(qdrant, collection)
    vector_store = QdrantVectorStore(client=qdrant, collection_name=collection)
    embed_model = _build_embed_model()
    return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)


@lru_cache(maxsize=128)
def _cached_query_engine(org_id: str) -> RetrieverQueryEngine:
    logger.info("Building RetrieverQueryEngine for org_id=%s", org_id)
    index = _cached_vector_index()
    llm = _build_chat_llm()
    top_k = _env_int("CREDBL_RAG_TOP_K", 5)
    final_similarity_cutoff = float(os.getenv("CREDBL_RAG_SIMILARITY_CUTOFF", "0.65"))

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
        filters=_metadata_filters_for_org(org_id),
    )

    node_postprocessors = [
        SimilarityPostprocessor(similarity_cutoff=final_similarity_cutoff),
    ]

    response_synthesizer = get_response_synthesizer(
        llm=llm,
        response_mode=ResponseMode.COMPACT,
        text_qa_template=STRICT_CONTEXT_QA_PROMPT,
    )

    return RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=node_postprocessors,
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


def _run_query_with_history(payload: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(payload.get("prompt") or "").strip()
    chat_history = payload.get("history") or []
    query_text = _build_query_with_history(prompt, chat_history)
    if not query_text:
        logger.info("RAG skipped empty query after history merge.")
        return {"answer": "", "sources": []}

    oid = rag_org_id.get()
    if not oid:
        raise RuntimeError("Missing RAG org scope (org_id).")

    logger.info(
        "RAG query start org=%s query_chars=%d history_turns_cap=%d",
        oid,
        len(query_text),
        min(len(chat_history or []), MAX_HISTORY_TURNS),
    )
    engine = _cached_query_engine(oid)
    response = engine.query(query_text)
    sources: List[Dict[str, Any]] = []
    for ns in response.source_nodes:
        node = ns.node
        sources.append(
            {
                "text": node.get_content(),
                "score": ns.score,
                "metadata": dict(node.metadata) if node.metadata else {},
            }
        )
    answer = response.response or ""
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
