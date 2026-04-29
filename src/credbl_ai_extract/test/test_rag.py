from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

pytest.importorskip("llama_index")

from credbl_ai_extract.backend import rag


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
            metadata={"object_id": "s3://bucket/file.pdf", "section_title": "Lease Terms"},
        ),
        score=0.91,
    )

    class _FakeLlm:
        captured_prompt = ""

        def complete(self, prompt: str) -> SimpleNamespace:
            self.captured_prompt = prompt
            return SimpleNamespace(text="The cap is 3% annually. [1]")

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

    assert out["answer"] == "The cap is 3% annually. [1]"
    assert len(out["sources"]) == 1
    assert "Conversation history (oldest first):" in fake_llm.captured_prompt
    assert "Current user question: What is the rent growth cap?" in fake_llm.captured_prompt
    assert "[1] | Lease Terms | object_id=s3://bucket/file.pdf" in fake_llm.captured_prompt
