"""Lightweight, reproducible metrics for generated answers and citations."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_CITATION_PATTERN = re.compile(r"\[([^\[\]\r\n]+)\]")
_WORD_PATTERN = re.compile(r"\w+", re.UNICODE)


def _required_text(record: Mapping[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"example {index} needs a non-empty {key}")
    return value.strip()


def _citations_in(text: str) -> set[str]:
    return {
        f"[{match.strip()}]"
        for match in _CITATION_PATTERN.findall(text)
        if match.strip()
    }


def _citation_set(value: Any, key: str, index: int) -> set[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"example {index} {key} must be a list of non-empty strings")
    return _citations_in(" ".join(value))


def _answer_token_metrics(answer: str, reference: str) -> dict[str, float]:
    answer_tokens = _WORD_PATTERN.findall(_CITATION_PATTERN.sub(" ", answer).casefold())
    reference_tokens = _WORD_PATTERN.findall(
        _CITATION_PATTERN.sub(" ", reference).casefold()
    )
    overlap = sum((Counter(answer_tokens) & Counter(reference_tokens)).values())
    precision = overlap / len(answer_tokens) if answer_tokens else 0.0
    recall = overlap / len(reference_tokens) if reference_tokens else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "answer_token_precision": precision,
        "answer_token_recall": recall,
        "answer_token_f1": f1,
    }


def _citation_metrics(
    answer: str,
    reference_citations: set[str] | None,
    available_citations: set[str] | None,
) -> dict[str, float | None]:
    generated = _citations_in(answer)
    precision = (
        len(generated & available_citations) / len(generated)
        if generated and available_citations is not None
        else None
    )
    recall = (
        len(generated & reference_citations) / len(reference_citations)
        if reference_citations
        else None
    )
    return {"citation_precision": precision, "citation_recall": recall}


def evaluate_generations(
    examples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score answers against references and optional citation annotations.

    Each example requires ``question``, ``reference_answer``, and ``answer``.
    Optional ``reference_citations`` and ``available_citations`` lists enable
    citation recall and citation precision respectively.
    """
    if isinstance(examples, (str, bytes)) or not examples:
        raise ValueError("examples must be a non-empty sequence of mappings")

    rows: list[dict[str, Any]] = []
    for index, example in enumerate(examples, start=1):
        if not isinstance(example, Mapping):
            raise TypeError(f"example {index} must be a mapping")
        question = _required_text(example, "question", index)
        answer = _required_text(example, "answer", index)
        reference = _required_text(example, "reference_answer", index)
        reference_citations = _citation_set(
            example.get("reference_citations"), "reference_citations", index
        )
        available_citations = _citation_set(
            example.get("available_citations"), "available_citations", index
        )

        row = {
            "id": example.get("id", f"example-{index}"),
            "question": question,
            **_answer_token_metrics(answer, reference),
            **_citation_metrics(answer, reference_citations, available_citations),
        }
        rows.append(row)

    metrics: dict[str, float | None] = {}
    for name in (
        "answer_token_precision",
        "answer_token_recall",
        "answer_token_f1",
        "citation_precision",
        "citation_recall",
    ):
        values = [row[name] for row in rows if row[name] is not None]
        metrics[name] = sum(values) / len(values) if values else None

    return {
        "example_count": len(rows),
        "metrics": metrics,
        "per_example": rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate a JSON list of reference and generated answer records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file containing evaluation examples")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON report (prints to stdout by default)",
    )
    args = parser.parse_args(argv)

    examples = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(examples, list):
        raise TypeError("input JSON must contain a list of evaluation examples")
    report = evaluate_generations(examples)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()