"""Tests for the cross-encoder reranker."""

from __future__ import annotations

import os
from typing import Any, Sequence

import pytest

from researchmind.retrieval.reranker import CrossEncoderReranker


@pytest.fixture
def candidates() -> list[dict[str, Any]]:
    return [
        {"chunk_id": "p1::0", "arxiv_id": "p1", "text": "irrelevant background", "score": 0.9, "source": "bm25"},
        {"chunk_id": "p2::0", "arxiv_id": "p2", "text": "cat resting on the rug", "score": 0.5, "source": "faiss"},
        {"chunk_id": "p3::0", "arxiv_id": "p3", "text": "unrelated optimization methods", "score": 0.4, "source": "hybrid"},
        {"chunk_id": "p4::0", "arxiv_id": "p4", "text": "feline sleep behavior", "score": 0.3, "source": "bm25"},
        {"chunk_id": "p5::0", "arxiv_id": "p5", "text": "empty text candidate", "score": 0.2, "source": "faiss"},
        {"chunk_id": "p6::0", "arxiv_id": "p6", "text": "retrieval evaluation", "score": 0.1, "source": "hybrid"},
        {"chunk_id": "p7::0", "arxiv_id": "p7", "text": "cross attention scoring", "score": 0.6, "source": "bm25"},
        {"chunk_id": "p8::0", "arxiv_id": "p8", "text": "research paper search", "score": 0.7, "source": "faiss"},
        {"chunk_id": "p9::0", "arxiv_id": "p9", "text": "", "score": 0.8, "source": "hybrid"},
    ]


class FakeCrossEncoder:
    def predict(
        self,
        pairs: Sequence[tuple[str, str]],
        **_: Any,
    ) -> list[float]:
        scores = []
        for _, text in pairs:
            text = text.casefold()
            scores.append(2.0 if "cat resting" in text else 1.0 if "feline" in text else 0.0)
        return scores


def test_rerank_reorders_and_preserves_input_fields(
    candidates: list[dict[str, Any]]
) -> None:
    reranker = CrossEncoderReranker(
        model=FakeCrossEncoder(), model_name="test-reranker", device="cpu"
    )
    results = reranker.rerank("where does a cat rest?", candidates, top_n=3)

    assert [row["chunk_id"] for row in results] == ["p2::0", "p4::0", "p1::0"]
    assert results[0]["source"] == "reranked"
    assert results[0]["rank"] == 1
    assert results[0]["score"] == 2.0
    assert results[0]["prior_score"] == 0.5
    assert results[0]["arxiv_id"] == "p2"
    assert results[0]["text"] == candidates[1]["text"]
    assert results[0]["chunk_id"] == candidates[1]["chunk_id"]
    assert set(candidates[1]) <= results[0].keys()
    assert results[0]["prior_score"] == candidates[1]["score"]
    assert results[0]["source"] != candidates[1]["source"]


def test_empty_candidates_and_nonpositive_top_n(
    candidates: list[dict[str, Any]]
) -> None:
    reranker = CrossEncoderReranker(
        model=FakeCrossEncoder(), model_name="test-reranker", device="cpu"
    )
    assert reranker.rerank("question", []) == []
    assert reranker.rerank("question", candidates, top_n=0) == []


def test_empty_text_candidate_is_scored(
    candidates: list[dict[str, Any]]
) -> None:
    reranker = CrossEncoderReranker(
        model=FakeCrossEncoder(), model_name="test-reranker", device="cpu"
    )
    results = reranker.rerank("question", [candidates[-1]], top_n=1)
    assert results[0]["text"] == ""
    assert results[0]["prior_score"] == 0.8
    assert results[0]["source"] == "reranked"


# Keep model-download tests opt-in so the default suite works offline.
@pytest.mark.skipif(
    os.environ.get("RESEARCHMIND_RUN_MODEL_TESTS") != "1",
    reason="Set RESEARCHMIND_RUN_MODEL_TESTS=1 to download/load the reranker model",
)
def test_downloaded_cross_encoder_scores_relevant_candidate_first(
    candidates: list[dict[str, Any]]
) -> None:
    reranker = CrossEncoderReranker(batch_size=2)
    results = reranker.rerank("Where does a cat rest?", candidates, top_n=2)
    assert results[0]["chunk_id"] == "p2::0"
