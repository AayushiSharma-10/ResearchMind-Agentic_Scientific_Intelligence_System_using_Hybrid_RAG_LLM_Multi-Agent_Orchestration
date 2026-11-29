"""Tests for end-to-end benchmark scoring and validation."""

from __future__ import annotations

import pytest

from researchmind.evaluation.benchmark import run_benchmark


def test_benchmark_combines_pipeline_retrieval_and_generation_scores() -> None:
    outputs = {
        "Question one?": {
            "answer": "Rank fusion combines ranked results. [1]",
            "evidence": [
                {"arxiv_id": "paper-1", "citation_id": "[1]"},
                {"arxiv_id": "paper-2", "citation_id": "[2]"},
            ],
            "claim_verification": [{"status": "supported"}],
            "timings": {"total": 0.2},
        },
        "Question two?": {
            "answer": "A different answer.",
            "evidence": [{"arxiv_id": "paper-x", "citation_id": "[1]"}],
        },
    }
    examples = [
        {
            "id": "q1",
            "question": "Question one?",
            "relevant_arxiv_ids": ["paper-1"],
            "reference_answer": "Rank fusion combines ranked results.",
            "reference_citations": ["[1]"],
        },
        {
            "id": "q2",
            "question": "Question two?",
            "relevant_arxiv_ids": ["paper-3"],
            "reference_answer": "The third paper is relevant.",
        },
    ]

    report = run_benchmark(examples, outputs.__getitem__, k=2)

    assert report["query_count"] == 2
    assert report["retrieval"]["recall@2"] == 0.5
    assert report["generation"]["answer_token_f1"] > 0.0
    assert report["per_query"][0]["retrieved_arxiv_ids"] == ["paper-1", "paper-2"]
    assert report["per_query"][0]["claim_verification"] == [{"status": "supported"}]


def test_benchmark_rejects_invalid_cutoff_before_running_pipeline() -> None:
    called = False

    def runner(question: str):
        nonlocal called
        called = True
        return {}

    with pytest.raises(ValueError, match="k must be"):
        run_benchmark(
            [
                {
                    "question": "Question?",
                    "reference_answer": "Answer.",
                    "relevant_arxiv_ids": ["paper-1"],
                }
            ],
            runner,
            k=0,
        )

    assert not called


def test_benchmark_rejects_invalid_citation_labels_before_running_pipeline() -> None:
    called = False

    def runner(question: str):
        nonlocal called
        called = True
        return {}

    with pytest.raises(ValueError, match="reference_citations"):
        run_benchmark(
            [
                {
                    "question": "Question?",
                    "reference_answer": "Answer.",
                    "relevant_arxiv_ids": ["paper-1"],
                    "reference_citations": "[1]",
                }
            ],
            runner,
        )

    assert not called
