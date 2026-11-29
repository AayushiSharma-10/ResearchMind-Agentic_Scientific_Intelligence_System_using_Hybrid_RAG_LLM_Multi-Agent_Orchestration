"""Tests for Retriever-node state handling using a model-free fake retriever."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from researchmind.agents.retriever_agent import (
    configure_retriever,
    retriever_node,
)


def result(
    chunk_id: str,
    arxiv_id: str,
    text: str,
    score: float,
    rank: int = 1,
    **fields: Any,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "arxiv_id": arxiv_id,
        "text": text,
        "score": score,
        "rank": rank,
        "source": "faiss",
        **fields,
    }


class FakeRetriever:
    def __init__(
        self,
        results_by_query: Mapping[str, list[dict[str, Any]]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results_by_query = dict(results_by_query or {})
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        self.calls.append((query, k))
        if self.error is not None:
            raise self.error
        return self.results_by_query.get(query, [])[:k]


@pytest.fixture(autouse=True)
def clear_configured_retriever():
    configure_retriever(None)
    yield
    configure_retriever(None)


def test_single_query_falls_back_to_original_query() -> None:
    fake = FakeRetriever(
        {"find evidence": [result("c1", "p1", "evidence text", 0.8)]}
    )
    configure_retriever(fake)

    update = retriever_node({"query": "find evidence"})

    assert fake.calls == [("find evidence", 20)]
    assert update["retrieval_round"] == 1
    assert update["passages"][0]["matched_sub_query"] == "find evidence"
    assert update["passages"][0]["citation_id"] == "[1]"
    assert update["retrieval_stop"] is False


def test_state_retriever_and_top_k_override_global_defaults() -> None:
    fake = FakeRetriever(
        {
            "question": [
                result("c1", "p1", "first passage", 0.9),
                result("c2", "p2", "second passage", 0.8),
            ]
        }
    )

    update = retriever_node(
        {"query": "question", "retriever": fake, "top_k": 1}
    )

    assert fake.calls == [("question", 20)]
    assert len(update["passages"]) == 1
    assert update["passages"][0]["arxiv_id"] == "p1"


def test_multiple_subqueries_and_duplicate_queries_are_deduplicated() -> None:
    fake = FakeRetriever(
        {
            "query one": [result("c1", "p1", "first", 0.9)],
            "query two": [result("c2", "p2", "second", 0.8)],
        }
    )
    configure_retriever(fake)

    update = retriever_node(
        {
            "query": "ignored fallback",
            "sub_queries": ["query one", " query one ", "query two"],
        }
    )

    assert [query for query, _ in fake.calls] == ["query one", "query two"]
    assert [passage["arxiv_id"] for passage in update["passages"]] == ["p1", "p2"]
    assert [passage["matched_sub_query"] for passage in update["passages"]] == [
        "query one",
        "query two",
    ]


def test_duplicate_chunks_keep_highest_score_and_citation_mapping() -> None:
    fake = FakeRetriever(
        {
            "query one": [result("same", "p1", "passage text", 0.4)],
            "query two": [
                result("same", "p1", "passage text", 0.9, section="Methods")
            ],
        }
    )
    configure_retriever(fake)

    update = retriever_node({"sub_queries": ["query one", "query two"]})

    assert len(update["passages"]) == 1
    passage = update["passages"][0]
    assert passage["score"] == 0.9
    assert passage["matched_sub_query"] == "query two"
    assert passage["citation_id"] == "[1]"
    assert passage["arxiv_id"] == "p1"
    assert passage["section"] == "Methods"
    assert passage["text"] == "passage text"
    assert passage["chunk_identity"] == "p1::same"


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([0.8, 0.5], True), ([0.8], False), ([0.0, -0.1], False)],
)
def test_evidence_sufficiency_uses_passage_count_and_score(
    scores: list[float], expected: bool
) -> None:
    results = [
        result(f"c{index}", f"p{index}", f"text {index}", score, index + 1)
        for index, score in enumerate(scores)
    ]
    fake = FakeRetriever({"question": results})
    configure_retriever(fake)

    update = retriever_node({"query": "question"})

    assert update["evidence_sufficient"] is expected


def test_second_round_merges_new_evidence_and_keeps_old_citation() -> None:
    old = result("old", "p1", "already retrieved", 0.6)
    old.update(
        {
            "citation_id": "[1]",
            "citation_number": 1,
            "chunk_identity": "p1::old",
            "matched_sub_query": "first query",
        }
    )
    fake = FakeRetriever(
        {
            "missing claim query": [
                result("old", "p1", "already retrieved", 1.0),
                result("new", "p2", "new evidence", 0.7),
            ]
        }
    )
    configure_retriever(fake)

    update = retriever_node(
        {
            "retrieval_round": 1,
            "max_rounds": 2,
            "passages": [old],
            "missing_evidence_queries": ["missing claim query"],
        }
    )

    assert fake.calls == [("missing claim query", 40)]
    assert update["retrieval_round"] == 2
    assert update["retrieval_stop"] is True
    assert [passage["chunk_id"] for passage in update["passages"]] == ["old", "new"]
    assert update["passages"][0]["citation_id"] == "[1]"
    assert update["passages"][1]["citation_id"] == "[2]"
    assert update["passages"][1]["arxiv_id"] == "p2"
    assert update["retrieval_log"][-1]["excluded_existing_count"] == 1


def test_max_rounds_blocks_another_verifier_requested_round() -> None:
    old = result("old", "p1", "old passage", 0.8)
    fake = FakeRetriever()
    configure_retriever(fake)

    update = retriever_node(
        {
            "retrieval_round": 2,
            "max_rounds": 2,
            "passages": [old],
            "verifier_feedback": "Need more supporting evidence",
        }
    )

    assert fake.calls == []
    assert update["retrieval_stop"] is True
    assert update["retrieval_round"] == 2
    assert update["passages"][0]["text"] == "old passage"
    assert update["retrieval_log"][-1]["reason"] == "max_rounds_reached"


def test_round_above_max_rounds_stops_without_retrieval() -> None:
    fake = FakeRetriever()
    configure_retriever(fake)

    update = retriever_node(
        {"retrieval_round": 3, "max_rounds": 2, "query": "should not run"}
    )

    assert fake.calls == []
    assert update["retrieval_stop"] is True
    assert update["retrieval_round"] == 3


def test_empty_results_and_very_short_query_are_safe() -> None:
    fake = FakeRetriever({"AI": []})
    configure_retriever(fake)

    update = retriever_node({"query": "AI"})

    assert fake.calls == [("AI", 20)]
    assert update["passages"] == []
    assert update["evidence_sufficient"] is False
    assert update["retrieval_error"] is None


def test_retriever_error_is_returned_in_state() -> None:
    fake = FakeRetriever(error=OSError("index unavailable"))
    configure_retriever(fake)

    update = retriever_node({"query": "find evidence"})

    assert "OSError: index unavailable" in update["retrieval_error"]
    assert update["passages"] == []
    assert update["retrieval_log"][-1]["query_log"][0]["error"]


def test_unconfigured_retriever_returns_clear_error() -> None:
    update = retriever_node({"query": "find evidence"})

    assert "No retriever is configured" in update["retrieval_error"]
    assert update["retrieval_round"] == 1


def test_node_returns_only_fields_it_updates() -> None:
    fake = FakeRetriever({"query": [result("c1", "p1", "evidence", 0.7)]})
    configure_retriever(fake)

    update = retriever_node(
        {
            "query": "query",
            "unrelated_state_field": "preserve in graph state",
            "planner_metadata": {"owner": "Member 1"},
        }
    )

    assert set(update) == {
        "retrieval_round",
        "max_rounds",
        "passages",
        "evidence_sufficient",
        "retrieval_log",
        "retrieval_stop",
        "retrieval_error",
    }


def test_page_start_is_available_as_citation_page() -> None:
    fake = FakeRetriever(
        {
            "find evidence": [
                result("c1", "p1", "evidence", 0.7, page_start=12, section="Results")
            ]
        }
    )
    configure_retriever(fake)

    passage = retriever_node({"query": "find evidence"})["passages"][0]

    assert passage["page_start"] == 12
    assert passage["page"] == 12
    assert passage["section"] == "Results"
