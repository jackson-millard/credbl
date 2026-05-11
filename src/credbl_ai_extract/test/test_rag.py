from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

pytest.importorskip("llama_index")

from llama_index.core import Settings
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.types import MessageRole
from llama_index.core.chat_engine.types import AgentChatResponse
from llama_index.core.llms.llm import LLM
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore, TextNode

from credbl_ai_extract.backend import rag


def _stub_configure_settings() -> None:
    """Avoid GoogleGenAI network validation in unit tests."""
    llm = MagicMock(spec=LLM)
    llm.callback_manager = MagicMock()
    llm.metadata = MagicMock(context_window=32000, system_role=MessageRole.SYSTEM)
    Settings.llm = llm
    embed = MagicMock(spec=BaseEmbedding)
    embed.callback_manager = MagicMock()
    Settings.embed_model = embed


def test_rag_hybrid_requested_defaults_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_RAG_HYBRID", raising=False)
    monkeypatch.delenv("CREDBL_RAG_HYBRID_ENABLED", raising=False)
    assert rag._rag_hybrid_requested() is True


def test_rag_hybrid_requested_explicit_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDBL_RAG_HYBRID", "0")
    assert rag._rag_hybrid_requested() is False


def test_rag_hybrid_requested_enabled_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_RAG_HYBRID", raising=False)
    monkeypatch.setenv("CREDBL_RAG_HYBRID_ENABLED", "1")
    assert rag._rag_hybrid_requested() is True


@dataclass
class _FakeNode:
    text: str
    metadata: dict

    def get_content(self) -> str:
        return self.text


@dataclass
class _FakeNodeWithScore:
    node: _FakeNode
    score: float | None


def test_node_text_for_table_includes_summary_and_table_df() -> None:
    node = _FakeNodeWithScore(
        node=_FakeNode(
            text="Demographics table chunk.",
            metadata={
                "is_table": True,
                "table_summary": "Income by radius demographics.",
                "table_df": "Radius,Income\n1 mile,$90,000\n3 mile,$92,807",
            },
        ),
        score=0.9,
    )
    text = rag._node_text(node)
    assert "Demographics table chunk." in text
    assert "Table summary:\nIncome by radius demographics." in text
    assert "Table data:\nRadius,Income" in text


def test_node_text_for_table_without_table_df_falls_back_cleanly() -> None:
    node = _FakeNodeWithScore(
        node=_FakeNode(
            text="Demographics table chunk.",
            metadata={"is_table": True, "table_summary": "Income by radius demographics."},
        ),
        score=0.9,
    )
    text = rag._node_text(node)
    assert "Demographics table chunk." in text
    assert "Table summary:\nIncome by radius demographics." in text
    assert "Table data:\nDemographics table chunk." in text


def test_table_text_fallback_used_when_table_df_missing() -> None:
    node = _FakeNodeWithScore(
        node=_FakeNode(
            text="Parsed table body rows.",
            metadata={"is_table": True, "table_summary": "Summary only here."},
        ),
        score=0.9,
    )
    assert rag._table_text_fallback_used(node) is True


def test_node_text_non_table_unchanged() -> None:
    node = _FakeNodeWithScore(
        node=_FakeNode(
            text="Standard prose chunk content.",
            metadata={"is_table": False, "table_summary": "ignored", "table_df": "ignored"},
        ),
        score=0.9,
    )
    assert rag._node_text(node) == "Standard prose chunk content."


def test_metadata_filters_include_property_id_when_present() -> None:
    filters = rag._metadata_filters_for_scope("org_1", property_id="prop_123")
    assert len(filters.filters) == 2
    assert filters.filters[0].key == "org_id"
    assert filters.filters[0].value == "org_1"
    assert filters.filters[1].key == "property_id"
    assert filters.filters[1].value == "prop_123"


def test_metadata_filters_include_property_ids_when_present() -> None:
    filters = rag._metadata_filters_for_scope("org_1", property_ids=["prop_123", "prop_456"])
    assert len(filters.filters) == 2
    assert filters.filters[0].key == "org_id"
    assert filters.filters[0].value == "org_1"
    assert filters.filters[1].key == "property_id"
    assert filters.filters[1].operator == rag.FilterOperator.IN
    assert filters.filters[1].value == ["prop_123", "prop_456"]


def test_metadata_filters_default_to_org_only_without_explicit_property() -> None:
    filters = rag._metadata_filters_for_scope("org_1")
    assert len(filters.filters) == 1
    assert filters.filters[0].key == "org_id"
    assert filters.filters[0].value == "org_1"


def test_resolve_property_scope_uses_explicit_only() -> None:
    history = [HumanMessage(content="tell me about 7600 n barrington rd")]
    pids, address = rag._resolve_property_scope(
        prompt="what about 1551 busse rd taxes?",
        chat_history=history,
        explicit_property_ids=None,
        explicit_property_id=None,
        explicit_property_address="1551 Busse Road",
    )
    assert pids is None
    assert address == "1551 busse rd"

    pids2, address2 = rag._resolve_property_scope(
        prompt="what about 1551 busse rd taxes?",
        chat_history=history,
        explicit_property_ids=None,
        explicit_property_id=None,
        explicit_property_address=None,
    )
    assert pids2 is None
    assert address2 is None

    pids3, address3 = rag._resolve_property_scope(
        prompt="what are expenses?",
        chat_history=history,
        explicit_property_ids=None,
        explicit_property_id="prop_abc",
        explicit_property_address=None,
    )
    assert pids3 == ["prop_abc"]
    assert address3 is None

    pids4, address4 = rag._resolve_property_scope(
        prompt="what are expenses?",
        chat_history=history,
        explicit_property_ids=["prop_2", "prop_1", "prop_2"],
        explicit_property_id="prop_abc",
        explicit_property_address="1551 Busse Road",
    )
    assert pids4 == ["prop_1", "prop_2"]
    assert address4 is None


def test_answer_from_qdrant_empty_sources_returns_empty_context_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    rag.clear_rag_cache()
    mock_engine = MagicMock()
    mock_engine.chat.return_value = AgentChatResponse(
        response="ignored",
        source_nodes=[],
    )
    with (
        patch.object(rag, "_configure_settings", side_effect=_stub_configure_settings),
        patch.object(rag, "_FilteredHybridRetriever", return_value=MagicMock()),
        patch.object(rag, "CondensePlusContextChatEngine") as mce,
    ):
        mce.from_defaults.return_value = mock_engine
        out = rag.answer_from_qdrant("What are the terms?", "org_test", [])
    assert out["sources"] == []
    assert out["answer"] == rag.EMPTY_CONTEXT_ANSWER


def test_answer_from_qdrant_maps_sources_and_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    rag.clear_rag_cache()
    tn = TextNode(
        text="The rent growth cap is 3% annually.",
        metadata={
            "object_id": "s3://bucket/file.pdf",
            "upload_file_name": "Maple_Plaza_OM.pdf",
            "page_number": 12,
            "section_title": "Lease Terms",
            "property_address": "1551 busse rd",
            "city": "elk grove village",
            "state": "IL",
            "zip": "60007",
            "market": "chicago",
            "submarket": "nw o'hare",
            "owner": "example owner llc",
        },
    )
    ns = NodeWithScore(node=tn, score=0.91)
    expected_answer = (
        "The cap is 3% annually. (1)\n\nSources:\n(1) [Maple_Plaza_OM.pdf p.12]"
    )
    mock_engine = MagicMock()
    mock_engine.chat.return_value = AgentChatResponse(
        response=expected_answer,
        source_nodes=[ns],
    )
    with (
        patch.object(rag, "_configure_settings", side_effect=_stub_configure_settings),
        patch.object(rag, "_FilteredHybridRetriever", return_value=MagicMock()),
        patch.object(rag, "CondensePlusContextChatEngine") as mce,
    ):
        mce.from_defaults.return_value = mock_engine
        out = rag.answer_from_qdrant(
            "What is the rent growth cap?",
            "org_test",
            [
                HumanMessage(content="Summarize Maple Plaza lease terms."),
                AIMessage(content="I found lease terms in the OM."),
            ],
        )

    assert out["answer"] == expected_answer
    assert len(out["sources"]) == 1
    assert "rent growth cap" in out["sources"][0]["text"]


def test_answer_from_qdrant_includes_rerank_postprocessor_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("CREDBL_RAG_RERANK", "1")
    rag.clear_rag_cache()
    mock_engine = MagicMock()
    mock_engine.chat.return_value = AgentChatResponse(response="ok", source_nodes=[])
    captured: dict[str, Any] = {}

    def _capture_from_defaults(**kwargs: Any) -> MagicMock:
        captured["node_postprocessors"] = kwargs.get("node_postprocessors")
        return mock_engine

    mock_ce_cls = MagicMock()
    mock_ce_cls.from_defaults.side_effect = _capture_from_defaults

    with (
        patch.object(rag, "_configure_settings", side_effect=_stub_configure_settings),
        patch.object(rag, "_FilteredHybridRetriever", return_value=MagicMock()),
        patch.object(rag, "CondensePlusContextChatEngine", mock_ce_cls),
    ):
        rag.answer_from_qdrant("q", "org_test", [])

    pps = captured.get("node_postprocessors") or []
    # When sentence-transformers/torch are installed, rerank runs first; otherwise only citation.
    assert len(pps) >= 1
    assert isinstance(pps[-1], rag._CitationContextPostprocessor)
    if any(isinstance(p, SentenceTransformerRerank) for p in pps):
        assert isinstance(pps[0], SentenceTransformerRerank)


def test_normalize_source_metadata_sets_citation_file_and_pages() -> None:
    normalized = rag._normalize_source_metadata(
        {
            "source_file": "uploads/org_1/offering_memorandum/lease.pdf",
            "page_number": 7,
        }
    )
    assert normalized["citation_source_file"] == "uploads/org_1/offering_memorandum/lease.pdf"
    assert normalized["citation_page_start"] == 7
    assert normalized["citation_page_end"] == 7


def test_normalize_source_metadata_falls_back_to_object_id_and_page_range() -> None:
    normalized = rag._normalize_source_metadata(
        {
            "object_id": "s3://bucket/uploads/org_1/offering_memorandum/lease.pdf",
            "page_start": 3,
            "page_end": 5,
        }
    )
    assert normalized["citation_source_file"] == "s3://bucket/uploads/org_1/offering_memorandum/lease.pdf"
    assert normalized["citation_page_start"] == 3
    assert normalized["citation_page_end"] == 5


def test_normalize_source_metadata_sets_citation_display_name_from_upload_file_name() -> None:
    normalized = rag._normalize_source_metadata(
        {
            "upload_file_name": "Offering Memo.pdf",
            "source_file": "uploads/org_1/offering_memorandum/abc123.pdf",
            "page_number": 2,
        }
    )
    assert normalized["citation_display_name"] == "Offering Memo.pdf"


def test_citation_tag_uses_upload_file_name_and_page() -> None:
    tag = rag._citation_tag(
        {"upload_file_name": "OM.pdf", "page_number": 6},
        chunk_index=3,
    )
    assert tag == "[OM.pdf p.6]"


def test_citation_tag_page_range() -> None:
    tag = rag._citation_tag(
        {"upload_file_name": "x.pdf", "page_start": 2, "page_end": 5},
        chunk_index=2,
    )
    assert tag == "[x.pdf pp.2-5]"


def test_citation_tag_never_uses_hash_pdf_filename_fallback() -> None:
    tag = rag._citation_tag(
        {
            "source_file": "uploads/org_1/offering_memorandum/"
            "498326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550.pdf",
            "page_number": 4,
        },
        chunk_index=4,
    )
    assert tag == "[Chunk 4]"


def test_citation_tag_falls_back_to_chunk_when_page_unknown() -> None:
    tag = rag._citation_tag(
        {
            "upload_file_name": "OM.pdf",
        },
        chunk_index=5,
    )
    assert tag == "[Chunk 5]"


def test_filter_retrieved_nodes_skips_similarity_cutoff_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREDBL_RAG_SIMILARITY_CUTOFF", "0.5")
    hi = _FakeNodeWithScore(node=_FakeNode(text="a", metadata={}), score=0.1)
    lo = _FakeNodeWithScore(node=_FakeNode(text="b", metadata={}), score=0.9)
    kept = rag._filter_retrieved_nodes([hi, lo], apply_similarity_cutoff=False)
    texts = [rag._node_text(n) for n in kept]
    assert "a" in texts and "b" in texts


def test_normalize_source_metadata_skips_hash_pdf_display_name() -> None:
    normalized = rag._normalize_source_metadata(
        {
            "source_file": "uploads/org_1/offering_memorandum/"
            "498326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550.pdf",
            "page_number": 1,
        }
    )
    assert "citation_display_name" not in normalized
