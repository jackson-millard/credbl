"""Tests for Qdrant hybrid collection bootstrap and vector store factory."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("qdrant_client")

from credbl_ai_extract.backend.qdrant_vector_store_factory import (
    assert_qdrant_hybrid_collection_ready,
    ensure_hybrid_qdrant_collection,
    qdrant_hybrid_enabled,
    resolve_dense_embedding_vector_size,
)


def _collection_config(dense_keys: list[str], sparse_keys: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={k: object() for k in dense_keys},
                sparse_vectors={k: object() for k in sparse_keys},
            )
        )
    )


def test_qdrant_hybrid_enabled_defaults_true_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_QDRANT_HYBRID", raising=False)
    assert qdrant_hybrid_enabled() is True


def test_qdrant_hybrid_enabled_respects_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDBL_QDRANT_HYBRID", "0")
    assert qdrant_hybrid_enabled() is False


def test_resolve_dense_embedding_vector_size_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDBL_QDRANT_DENSE_VECTOR_SIZE", "3072")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert resolve_dense_embedding_vector_size() == 3072


def test_resolve_dense_embedding_vector_size_requires_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_QDRANT_DENSE_VECTOR_SIZE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CREDBL_QDRANT_DENSE_VECTOR_SIZE"):
        resolve_dense_embedding_vector_size()


def test_ensure_hybrid_skips_when_dense_only_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDBL_QDRANT_HYBRID", "0")
    client = MagicMock()
    ensure_hybrid_qdrant_collection(client, "c1")
    client.collection_exists.assert_not_called()


def test_ensure_hybrid_creates_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_QDRANT_HYBRID", raising=False)
    monkeypatch.setenv("CREDBL_QDRANT_DENSE_VECTOR_SIZE", "768")
    client = MagicMock()
    client.collection_exists.return_value = False
    client.get_collection.return_value = _collection_config(["text-dense"], ["text-sparse-new"])

    ensure_hybrid_qdrant_collection(client, "my_col")

    client.create_collection.assert_called_once()
    kwargs = client.create_collection.call_args.kwargs
    assert kwargs["collection_name"] == "my_col"
    assert "text-dense" in kwargs["vectors_config"]
    assert kwargs["vectors_config"]["text-dense"].size == 768
    assert "text-sparse-new" in kwargs["sparse_vectors_config"]
    client.get_collection.assert_called_once_with(collection_name="my_col")


def test_ensure_hybrid_no_create_when_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_QDRANT_HYBRID", raising=False)
    client = MagicMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = _collection_config(["text-dense"], ["text-sparse-new"])

    ensure_hybrid_qdrant_collection(client, "my_col")

    client.create_collection.assert_not_called()
    client.get_collection.assert_called_once_with(collection_name="my_col")


def test_ensure_hybrid_ignores_duplicate_create_race(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_QDRANT_HYBRID", raising=False)
    monkeypatch.setenv("CREDBL_QDRANT_DENSE_VECTOR_SIZE", "128")
    client = MagicMock()
    client.collection_exists.side_effect = [False, True]
    client.create_collection.side_effect = RuntimeError("already exists")
    client.get_collection.return_value = _collection_config(["text-dense"], ["text-sparse-new"])

    ensure_hybrid_qdrant_collection(client, "race_col")

    client.create_collection.assert_called_once()


def test_assert_qdrant_hybrid_collection_ready_rejects_wrong_schema() -> None:
    client = MagicMock()
    client.get_collection.return_value = _collection_config([], [])
    with pytest.raises(RuntimeError, match="schema mismatch"):
        assert_qdrant_hybrid_collection_ready(client, "bad")
