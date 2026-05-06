"""Shared QdrantVectorStore construction for ingestion and RAG (hybrid must match on read/write)."""

from __future__ import annotations

import logging
import os

from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    return value if value else default


def qdrant_hybrid_enabled() -> bool:
    """Sparse vectors + hybrid-capable collection (ingest and query must agree). Default on."""
    raw = os.getenv("CREDBL_QDRANT_HYBRID")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def expected_qdrant_vector_names() -> tuple[str, str]:
    """Configured dense/sparse vector names expected in hybrid-capable collections."""
    dense_name = _env_str("CREDBL_QDRANT_DENSE_VECTOR_NAME", "text-dense")
    sparse_name = _env_str("CREDBL_QDRANT_SPARSE_VECTOR_NAME", "text-sparse-new")
    return dense_name, sparse_name


def resolve_dense_embedding_vector_size() -> int:
    """
    Dense vector size for Qdrant ``VectorParams``.

    Prefer ``CREDBL_QDRANT_DENSE_VECTOR_SIZE`` when set; otherwise one Gemini text embedding
    probe (requires ``GEMINI_API_KEY``).
    """
    raw = os.getenv("CREDBL_QDRANT_DENSE_VECTOR_SIZE", "").strip()
    if raw:
        return int(raw)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Set CREDBL_QDRANT_DENSE_VECTOR_SIZE or GEMINI_API_KEY so Qdrant hybrid collection "
            "bootstrap can determine dense vector size."
        )
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

    model_name = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-2.5-flash").strip()
    embed = GoogleGenAIEmbedding(model_name=model_name, api_key=api_key)
    vec = embed.get_text_embedding("credbl-dense-dim-probe")
    if not vec:
        raise RuntimeError("Gemini embedding probe returned an empty vector.")
    return len(vec)


def ensure_hybrid_qdrant_collection(client: QdrantClient, collection_name: str) -> None:
    """
    Create the hybrid Qdrant collection when missing, then validate schema.

    No-op when ``CREDBL_QDRANT_HYBRID`` disables hybrid (legacy dense-only mode).
    """
    if not qdrant_hybrid_enabled():
        return

    dense_name, sparse_name = expected_qdrant_vector_names()
    if not client.collection_exists(collection_name=collection_name):
        try:
            client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    dense_name: qdrant_models.VectorParams(
                        size=resolve_dense_embedding_vector_size(),
                        distance=qdrant_models.Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    sparse_name: qdrant_models.SparseVectorParams(
                        index=qdrant_models.SparseIndexParams(),
                    ),
                },
            )
            logger.info("Created Qdrant hybrid collection %s", collection_name)
        except Exception:
            if client.collection_exists(collection_name=collection_name):
                logger.info(
                    "Qdrant collection %s already exists (concurrent create); continuing.",
                    collection_name,
                )
            else:
                raise

    assert_qdrant_hybrid_collection_ready(client, collection_name)


def assert_qdrant_hybrid_collection_ready(client: QdrantClient, collection_name: str) -> None:
    """
    Validate collection schema before hybrid ingestion/query to avoid partial writes followed by
    runtime vector-name failures.
    """
    dense_name, sparse_name = expected_qdrant_vector_names()
    info = client.get_collection(collection_name=collection_name)
    params = getattr(getattr(info, "config", None), "params", None)
    vectors = getattr(params, "vectors", None)
    sparse_vectors = getattr(params, "sparse_vectors", None)
    vectors_dict = vectors if isinstance(vectors, dict) else {}
    sparse_vectors_dict = sparse_vectors if isinstance(sparse_vectors, dict) else {}

    missing: list[str] = []
    if dense_name not in vectors_dict:
        missing.append(f"dense={dense_name}")
    if sparse_name not in sparse_vectors_dict:
        missing.append(f"sparse={sparse_name}")
    if missing:
        got_dense = ",".join(sorted(vectors_dict.keys())) or "-"
        got_sparse = ",".join(sorted(sparse_vectors_dict.keys())) or "-"
        raise RuntimeError(
            "Qdrant hybrid collection schema mismatch "
            f"(collection={collection_name}, expected={','.join(missing)}, "
            f"got_dense={got_dense}, got_sparse={got_sparse})."
        )


def build_qdrant_vector_store(
    client: QdrantClient,
    collection_name: str,
) -> QdrantVectorStore:
    """
    Build ``QdrantVectorStore`` consistent across worker, reindex CLI, and RAG.

    Hybrid (dense + sparse BM25) is the default. Set ``CREDBL_QDRANT_HYBRID=0`` for legacy
    dense-only mode against an existing collection without sparse vectors.
    """
    enable_hybrid = qdrant_hybrid_enabled()
    if not enable_hybrid:
        return QdrantVectorStore(client=client, collection_name=collection_name)

    sparse_model = os.getenv("CREDBL_QDRANT_SPARSE_MODEL", "qdrant/bm25").strip() or "qdrant/bm25"
    batch_size = _env_int("CREDBL_QDRANT_SPARSE_BATCH_SIZE", 64)
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        enable_hybrid=True,
        fastembed_sparse_model=sparse_model,
        batch_size=max(1, batch_size),
    )
