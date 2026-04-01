from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("llama_index")

from credible_ai_extract.backend.rag import (
    build_retrieval_query,
    expand_retrieval_queries,
    is_comparison_query,
    rerank_nodes_heuristic,
)


@dataclass
class _FakeNode:
    node_id: str
    text: str
    metadata: Dict[str, Any]

    def get_content(self) -> str:
        return self.text


def _fake_node_with_score(
    node_id: str,
    text: str,
    score: float,
    metadata: Dict[str, Any] | None = None,
) -> Any:
    node = _FakeNode(node_id=node_id, text=text, metadata=metadata or {})
    return SimpleNamespace(node=node, score=score)


def test_is_comparison_query_detects_superlatives() -> None:
    assert is_comparison_query("Which property has the highest cap rate?")
    assert is_comparison_query("Compare these three properties by NOI")
    assert not is_comparison_query("What is the cap rate for 123 Main St?")


def test_expand_retrieval_queries_for_comparison() -> None:
    base = "which property has highest cap rate"
    expanded = expand_retrieval_queries(base, comparison_style=True)
    assert expanded[0] == base
    assert len(expanded) == 3
    assert any("all properties" in q for q in expanded)


def test_build_retrieval_query_uses_minimal_context() -> None:
    history = [
        SimpleNamespace(content="We are looking at 123 Main Street property."),
        SimpleNamespace(content="What does the OM say about expenses?"),
    ]
    query = build_retrieval_query("Which has the highest cap rate?", history)
    assert "Which has the highest cap rate?" in query
    assert "context:" in query
    assert "123 Main Street" in query


def test_rerank_prefers_finance_percent_chunks() -> None:
    nodes = [
        _fake_node_with_score(
            node_id="a",
            text="Property A has cap rate 7.2% and NOI of $120,000.",
            score=0.55,
            metadata={"property_name": "Property A"},
        ),
        _fake_node_with_score(
            node_id="b",
            text="General neighborhood overview and demographics.",
            score=0.62,
            metadata={"property_name": "Property B"},
        ),
    ]

    reranked = rerank_nodes_heuristic(
        query="which property has the highest cap rate",
        nodes=nodes,  # type: ignore[arg-type]
        comparison_style=True,
    )
    assert reranked[0]["node_id"] == "a"
    assert reranked[0]["rerank_score"] > reranked[1]["rerank_score"]
