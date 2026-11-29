"""Tests for the LangGraph workflow using local fakes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from researchmind.agents import graph
from researchmind.agents.graph import build_workflow


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        self.calls.append((query, k))
        if query == "missing method details":
            return [
                {
                    "chunk_id": "paper-2::chunk-0",
                    "arxiv_id": "paper-2",
                    "text": "The method is reciprocal rank fusion.",
                    "score": 0.9,
                    "rank": 1,
                    "source": "bm25",
                }
            ]
        return [
            {
                "chunk_id": "paper-1::chunk-0",
                "arxiv_id": "paper-1",
                "text": "Ranked results can be combined.",
                "score": 0.8,
                "rank": 1,
                "source": "bm25",
            }
        ]


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        self.calls.append([dict(message) for message in messages])
        return self.responses.pop(0)


def test_graph_retrieves_follow_up_evidence_and_returns_api_shape() -> None:
    llm = FakeLLM(
        [
            "The method is reciprocal rank fusion. [1]",
            (
                '{"results":[{"claim_id":"C1","status":"insufficient",'
                '"evidence_ids":[],"reason":"The evidence does not name the method.",'
                '"follow_up_query":"missing method details"}]}'
            ),
            "Reciprocal rank fusion combines ranked results. [2]",
            (
                '{"results":[{"claim_id":"C1","status":"supported",'
                '"evidence_ids":["[2]"],"reason":"The passage names the method.",'
                '"follow_up_query":""}]}'
            ),
        ]
    )
    retriever = FakeRetriever()
    workflow = build_workflow(llm)

    result = workflow.invoke(
        {
            "query": "What method is used?",
            "passages": [],
            "retrieval_log": [],
            "retriever": retriever,
            "top_k": 3,
            "max_rounds": 2,
            "retrieval_round": 1,
            "retrieval_stop": False,
            "rerank_total_seconds": 0.0,
            "synthesis_total_seconds": 0.0,
            "verification_total_seconds": 0.0,
        }
    )

    assert result["retrieval_round"] == 2
    assert retriever.calls[0][0] == "What method is used?"
    assert retriever.calls[-1][0] == "missing method details"
    assert result["answer"] == "Reciprocal rank fusion combines ranked results. [2]"
    assert result["claim_verification"][0]["status"] == "supported"
    assert [row["citation_id"] for row in result["passages"]] == ["[1]", "[2]"]


def test_graph_returns_no_evidence_answer_without_loading_llm() -> None:
    class EmptyRetriever:
        def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
            return []

    llm = FakeLLM([])
    result = build_workflow(llm).invoke(
        {
            "query": "Question with no corpus matches",
            "passages": [],
            "retrieval_log": [],
            "retriever": EmptyRetriever(),
            "top_k": 2,
            "max_rounds": 1,
            "retrieval_round": 1,
            "retrieval_stop": False,
            "rerank_total_seconds": 0.0,
            "synthesis_total_seconds": 0.0,
            "verification_total_seconds": 0.0,
        }
    )

    assert "No retrieved evidence" in result["answer"]
    assert result["claim_verification"][0]["status"] == "insufficient"
    assert llm.calls == []


def test_run_pipeline_returns_api_contract(monkeypatch) -> None:
    llm = FakeLLM(
        [
            "Ranked results are combined. [1]",
            (
                '{"results":[{"claim_id":"C1","status":"supported",'
                '"evidence_ids":["[1]"],"reason":"The passage directly supports this.",'
                '"follow_up_query":""}]}'
            ),
        ]
    )
    monkeypatch.setattr(graph, "_default_workflow", lambda: build_workflow(llm))

    result = graph.run_pipeline(
        "How are ranked results combined?",
        {"retriever": FakeRetriever(), "top_k": 1},
    )

    assert {
        "answer",
        "evidence",
        "claim_verification",
        "retrieval_rounds",
        "timings",
    } <= result.keys()
    assert result["retrieval_rounds"] == 1
    assert result["evidence"][0]["citation_id"] == "[1]"
    assert result["claim_verification"][0]["status"] == "supported"
