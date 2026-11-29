"""Tests for answer and citation generation metrics."""

from __future__ import annotations

import json

import pytest

from researchmind.evaluation.generation_eval import evaluate_generations, main


def test_evaluate_generations_scores_answer_overlap_and_citations() -> None:
    report = evaluate_generations(
        [
            {
                "id": "q1",
                "question": "What combines ranked lists?",
                "reference_answer": "RRF combines ranked lists.",
                "answer": "RRF combines ranked lists. [1] [9]",
                "reference_citations": ["[1]"],
                "available_citations": ["[1]", "[2]"],
            }
        ]
    )

    assert report["example_count"] == 1
    assert report["metrics"]["answer_token_f1"] == 1.0
    assert report["metrics"]["citation_precision"] == 0.5
    assert report["metrics"]["citation_recall"] == 1.0
    assert report["per_example"][0]["id"] == "q1"


def test_evaluate_generations_marks_unannotated_citation_metrics_undefined() -> None:
    report = evaluate_generations(
        [
            {
                "question": "Question",
                "reference_answer": "Expected answer",
                "answer": "Generated answer [1]",
            }
        ]
    )

    assert report["metrics"]["citation_precision"] is None
    assert report["metrics"]["citation_recall"] is None


def test_evaluate_generations_rejects_empty_or_malformed_examples() -> None:
    with pytest.raises(ValueError, match="non-empty sequence"):
        evaluate_generations([])
    with pytest.raises(TypeError, match="mapping"):
        evaluate_generations(["not a record"])
    with pytest.raises(ValueError, match="reference_citations"):
        evaluate_generations(
            [
                {
                    "question": "Question",
                    "reference_answer": "Answer",
                    "answer": "Answer",
                    "reference_citations": "[1]",
                }
            ]
        )


def test_generation_eval_cli_writes_json_report(tmp_path) -> None:
    input_path = tmp_path / "examples.json"
    output_path = tmp_path / "reports" / "generation.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "question": "Question",
                    "reference_answer": "Expected answer",
                    "answer": "Expected answer",
                }
            ]
        ),
        encoding="utf-8",
    )

    main([str(input_path), "--output", str(output_path)])

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["example_count"] == 1
    assert report["metrics"]["answer_token_f1"] == 1.0
