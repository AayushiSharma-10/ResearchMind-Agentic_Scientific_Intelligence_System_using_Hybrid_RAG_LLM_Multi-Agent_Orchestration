"""Cross-module contract tests for the M1 -> M2 -> M3 -> evaluation chain.

These use the real M3 modules and the actual field conventions of M1 chunks
and M2 SearchResult records, but mock the LLM so no GGUF model is required.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from researchmind.agents.synthesis_agent import SynthesisAgent
from researchmind.evaluation.generation_eval import evaluate_generations
from researchmind.schemas import build_citation_map


class EchoLLM:
    """Deterministic generator that cites every passage it receives."""

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] | None = None

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        self.messages = [dict(message) for message in messages]
        user_text = messages[-1]["content"]
        labels = ["[1]", "[2]"] if "[2]" in user_text else ["[1]"]
        return "Retrieved evidence supports the claim " + " ".join(labels) + "."


def _m1_chunk(arxiv_id: str, chunk_index: int, text: str) -> dict[str, Any]:
    """Shape written by M1's ingestion/chunker.py."""
    return {
        "chunk_id": f"{arxiv_id}::chunk-{chunk_index:04d}",
        "arxiv_id": arxiv_id,
        "title": f"Paper {arxiv_id}",
        "authors": ["Test Author"],
        "published": "2025-01-01",
        "categories": ["cs.LG"],
        "chunk_index": chunk_index,
        "text": text,
    }


def _m2_search_result(chunk: dict[str, Any], rank: int, score: float) -> dict[str, Any]:
    """Shape produced by M2's retriever (SearchResult)."""
    return {
        "chunk_id": chunk["chunk_id"],
        "paper_id": chunk["arxiv_id"],
        "arxiv_id": chunk["arxiv_id"],
        "title": chunk["title"],
        "authors": chunk["authors"],
        "published": chunk["published"],
        "chunk_index": chunk["chunk_index"],
        "page": 3,
        "section": "Results",
        "text": chunk["text"],
        "score": score,
        "rank": rank,
        "source": "hybrid",
    }


def test_m1_to_m2_to_m3_citations_remain_traceable() -> None:
    chunk_a = _m1_chunk("arxiv-001", 0, "The first paper reports 91% accuracy.")
    chunk_b = _m1_chunk("arxiv-002", 2, "The second paper reports 87% accuracy.")
    passages = [
        _m2_search_result(chunk_a, rank=1, score=0.93),
        _m2_search_result(chunk_b, rank=2, score=0.88),
    ]

    # M2 writes retrieved evidence into state["passages"]; M4 uses state["query"].
    state = {"query": "What accuracies were reported?", "passages": passages}
    llm = EchoLLM()
    result = SynthesisAgent(llm)(state)

    assert result["generation_status"] == "success"
    assert result["answer"] == "Retrieved evidence supports the claim [1] [2]."
    assert set(result["citations"]) == {"[1]", "[2]"}
    assert result["citations"]["[1]"]["chunk_id"] == chunk_a["chunk_id"]
    assert result["citations"]["[2]"]["chunk_id"] == chunk_b["chunk_id"]
    assert result["evidence_ids"] == [chunk_a["chunk_id"], chunk_b["chunk_id"]]

    # The citation map produced by M3 is the same one exposed to the frontend.
    assert build_citation_map(passages)["[1]"]["chunk_id"] == result["evidence_ids"][0]

    # M3's structured result can be consumed directly by generation evaluation.
    report = evaluate_generations(
        [
            {
                "question": state["query"],
                "reference_answer": result["answer"],
                "answer": result["answer"],
                "available_citations": list(result["citations"]),
                "evidence_passages": [p["text"] for p in passages],
            }
        ]
    )
    assert report["metrics"]["citation_validity_rate"] == 1.0
    assert report["metrics"]["answer_token_f1"] == 1.0


def test_m3_state_update_keeps_keys_required_by_m4_graph() -> None:
    """The synthesis update must remain mergeable into M4's WorkflowState."""
    result = SynthesisAgent(EchoLLM())(
        {
            "query": "Question",
            "passages": [_m2_search_result(_m1_chunk("arxiv-1", 0, "Evidence."), 1, 0.9)],
        }
    )
    # Baseline keys consumed by the graph/API.
    assert isinstance(result["answer"], str) and result["answer"]
    assert isinstance(result["synthesis_seconds"], float)
    # M3 traceability additions.
    assert isinstance(result["citations"], dict)
    assert isinstance(result["evidence_ids"], list)
    assert isinstance(result["insufficient_evidence"], bool)
    assert isinstance(result["warnings"], list)
