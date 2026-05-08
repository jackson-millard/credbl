from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

pytest.importorskip("llama_index")

from credbl_ai_extract.backend import rag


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


def test_build_retrieval_queries_dual_query_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDBL_RAG_DUAL_QUERY", "1")
    with patch.object(rag, "_condense_for_retrieval", return_value="cap rate covenant details"):
        queries = rag._build_retrieval_queries("what about that cap rate?", [])
    assert queries == ["cap rate covenant details", "what about that cap rate?"]


def test_condense_for_retrieval_uses_llm_when_history_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREDBL_RAG_RETRIEVAL_CONDENSE", "1")

    class _FakeLlm:
        captured_prompt = ""

        def complete(self, prompt: str) -> SimpleNamespace:
            self.captured_prompt = prompt
            return SimpleNamespace(text="standalone query")

    fake_llm = _FakeLlm()
    with patch.object(rag, "_build_chat_llm", return_value=fake_llm):
        condensed = rag._condense_for_retrieval(
            "what's the rent growth cap?",
            [HumanMessage(content="Tell me about the Maple Plaza OM.")],
        )

    assert condensed == "standalone query"
    assert "Current user question: what's the rent growth cap?" in fake_llm.captured_prompt
    assert "Maple Plaza OM" in fake_llm.captured_prompt


def test_run_query_with_history_short_circuits_on_empty_sources() -> None:
    token = rag.rag_org_id.set("org_test")
    try:
        with (
            patch.object(rag, "_build_retrieval_queries", return_value=["query"]),
            patch.object(rag, "_retrieve_nodes_for_queries", return_value=[]),
            patch.object(rag, "_build_chat_llm", side_effect=AssertionError("llm should not run")),
        ):
            out = rag._run_query_with_history({"prompt": "What are the terms?", "history": []})
    finally:
        rag.rag_org_id.reset(token)

    assert out["sources"] == []
    assert out["answer"] == rag.EMPTY_CONTEXT_ANSWER


def test_run_query_with_history_uses_context_and_history_in_answer_prompt() -> None:
    token = rag.rag_org_id.set("org_test")
    node = _FakeNodeWithScore(
        node=_FakeNode(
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
        ),
        score=0.91,
    )

    class _FakeLlm:
        captured_prompt = ""

        def complete(self, prompt: str) -> SimpleNamespace:
            self.captured_prompt = prompt
            return SimpleNamespace(
                text=(
                    "The cap is 3% annually. (1)\n\n"
                    "Sources:\n"
                    "(1) [Maple_Plaza_OM.pdf p.12]"
                )
            )

    fake_llm = _FakeLlm()
    history = [
        HumanMessage(content="Summarize Maple Plaza lease terms."),
        AIMessage(content="I found lease terms in the OM."),
    ]
    try:
        with (
            patch.object(rag, "_build_retrieval_queries", return_value=["cap rate lease terms"]),
            patch.object(rag, "_retrieve_nodes_for_queries", return_value=[node]),
            patch.object(rag, "_build_chat_llm", return_value=fake_llm),
        ):
            out = rag._run_query_with_history(
                {"prompt": "What is the rent growth cap?", "history": history}
            )
    finally:
        rag.rag_org_id.reset(token)

    assert out["answer"] == (
        "The cap is 3% annually. (1)\n\nSources:\n(1) [Maple_Plaza_OM.pdf p.12]"
    )
    assert len(out["sources"]) == 1
    assert "Conversation history (oldest first):" in fake_llm.captured_prompt
    assert "Current user question: What is the rent growth cap?" in fake_llm.captured_prompt
    assert (
        "[Maple_Plaza_OM.pdf p.12] | Lease Terms | property_address=1551 busse rd | "
        "city=elk grove village | state=IL | zip=60007 | market=chicago | "
        "submarket=nw o'hare | owner=example owner llc"
    ) in fake_llm.captured_prompt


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


def test_retrieve_nodes_rerank_uses_first_query_and_postprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREDBL_RAG_RERANK", "1")
    monkeypatch.setenv("CREDBL_RAG_FINAL_TOP_K", "5")
    rag.clear_rag_cache()
    node = _FakeNodeWithScore(node=_FakeNode(text="chunk body", metadata={}), score=0.9)
    captured: dict[str, str | None] = {}

    class _FakeRerank:
        def postprocess_nodes(self, nodes, query_str=None, query_bundle=None):
            captured["query_str"] = query_str
            return nodes

    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = [node]

    with patch.object(rag, "_cached_retriever", return_value=fake_retriever):
        with patch.object(rag, "_cached_reranker", return_value=_FakeRerank()):
            out = rag._retrieve_nodes_for_queries(
                "org_1",
                ["condensed query", "raw query"],
                property_id="prop_z",
            )

    assert captured.get("query_str") == "condensed query"
    assert len(out) == 1


def test_filter_nodes_skips_similarity_cutoff_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREDBL_RAG_SIMILARITY_CUTOFF", "0.5")
    hi = _FakeNodeWithScore(node=_FakeNode(text="a", metadata={}), score=0.1)
    lo = _FakeNodeWithScore(node=_FakeNode(text="b", metadata={}), score=0.9)
    kept = rag._filter_nodes([hi, lo], apply_similarity_cutoff=False)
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
