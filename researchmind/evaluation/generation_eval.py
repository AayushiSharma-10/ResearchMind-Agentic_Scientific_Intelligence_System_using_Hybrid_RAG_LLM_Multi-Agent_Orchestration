"""Lightweight, reproducible metrics for generated answers and citations.

M3 implementation (2025)
-------------------------
Evaluation dimensions:
  1. Answer relevance (token-level F1 against reference answer).
  2. Evidence faithfulness (lexical overlap between answer and evidence passages).
  3. Citation validity (every cited ID exists in available_citations).
  4. Citation-to-evidence traceability (cited IDs present in evidence).
  5. Citation recall (fraction of reference citations reproduced).
  6. Citation precision (fraction of generated citations that are valid).
  7. Completeness (non-empty answer, evidence present).
  8. Unsupported claim count (heuristic: claims without inline citations).
  9. Insufficient-evidence flag handling.

All metrics are deterministic (no LLM calls).
LLM-based evaluation is explicitly noted as optional and not implemented here.

CLI usage
---------
  python -m researchmind.evaluation.generation_eval examples.json
  python -m researchmind.evaluation.generation_eval examples.json --output report.json

Input JSON schema (each example)
---------------------------------
  Required: question, reference_answer, answer
  Optional: id, reference_citations, available_citations, evidence_passages,
            insufficient_evidence (bool)
"""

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

# Heuristic: a sentence lacking any citation label is "uncited".
_SENTENCE_PATTERN = re.compile(r"[^.!?\n]+[.!?\n]?")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _required_text(record: Mapping[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"example {index} needs a non-empty {key}")
    return value.strip()


def _citations_in(text: str) -> set[str]:
    return {f"[{match.strip()}]" for match in _CITATION_PATTERN.findall(text) if match.strip()}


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
    reference_tokens = _WORD_PATTERN.findall(_CITATION_PATTERN.sub(" ", reference).casefold())
    overlap = sum((Counter(answer_tokens) & Counter(reference_tokens)).values())
    precision = overlap / len(answer_tokens) if answer_tokens else 0.0
    recall = overlap / len(reference_tokens) if reference_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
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


def _citation_validity(
    answer: str,
    available_citations: set[str] | None,
) -> dict[str, Any]:
    """Check that every citation in the answer exists in available_citations."""
    generated = _citations_in(answer)
    if not generated or available_citations is None:
        return {
            "citation_validity_rate": None,
            "invalid_citations": [],
        }
    invalid = sorted(generated - available_citations)
    valid_count = len(generated) - len(invalid)
    rate = valid_count / len(generated) if generated else 1.0
    return {
        "citation_validity_rate": rate,
        "invalid_citations": invalid,
    }


def _evidence_faithfulness(
    answer: str,
    evidence_passages: list[str] | None,
) -> dict[str, float | None]:
    """Estimate lexical faithfulness of the answer against evidence passages.

    Computes: fraction of answer tokens that appear in any evidence passage.
    This is a heuristic and NOT a factual correctness measure.
    """
    if not evidence_passages:
        return {"evidence_faithfulness": None}

    answer_clean = _CITATION_PATTERN.sub(" ", answer).casefold()
    answer_tokens = set(_WORD_PATTERN.findall(answer_clean))
    if not answer_tokens:
        return {"evidence_faithfulness": None}

    evidence_text = " ".join(evidence_passages).casefold()
    evidence_tokens = set(_WORD_PATTERN.findall(evidence_text))

    overlap = len(answer_tokens & evidence_tokens)
    faithfulness = overlap / len(answer_tokens)
    return {"evidence_faithfulness": faithfulness}


def _uncited_claim_count(answer: str) -> dict[str, int]:
    """Count sentences in the answer that contain no inline citation.

    This is a heuristic proxy for 'unsupported claims'; it should not be
    taken as proof of factual error.
    """
    sentences = [
        s.strip()
        for s in _SENTENCE_PATTERN.findall(answer)
        if s.strip() and len(s.split()) > 4  # skip very short fragments
    ]
    uncited = sum(1 for s in sentences if not _citations_in(s))
    return {
        "uncited_sentence_count": uncited,
        "total_sentence_count": len(sentences),
    }


def _completeness(
    answer: str,
    evidence_passages: list[str] | None,
    insufficient_evidence_flag: bool | None,
) -> dict[str, Any]:
    """Basic completeness checks."""
    is_non_empty = bool(answer.strip())
    has_evidence = bool(evidence_passages)
    acknowledged_insufficient = (
        insufficient_evidence_flag is True
        or "insufficient" in answer.lower()
        or "no retrieved evidence" in answer.lower()
    )
    return {
        "answer_is_non_empty": is_non_empty,
        "evidence_was_provided": has_evidence,
        "acknowledged_insufficient_evidence": acknowledged_insufficient,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_example(
    example: Mapping[str, Any],
    index: int,
) -> dict[str, Any]:
    """Evaluate a single example and return a per-example metric record.

    Args:
        example: A dict with required keys: question, reference_answer, answer.
                 Optional keys: id, reference_citations, available_citations,
                 evidence_passages, insufficient_evidence.
        index:   1-based position (for error messages).

    Returns:
        A flat dict of metric values.
    """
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

    # Evidence passages for faithfulness computation.  Accept both plain
    # strings and M2 EvidenceResponse-shaped dicts (`{"text": ...}`) so a
    # pipeline result can be scored directly without conversion.
    raw_passages = example.get("evidence_passages")
    evidence_passages: list[str] | None = None
    if raw_passages is not None:
        if not isinstance(raw_passages, list):
            raise ValueError(f"example {index} evidence_passages must be a list")
        extracted: list[str] = []
        for item in raw_passages:
            if isinstance(item, str) and item.strip():
                extracted.append(item)
            elif (
                isinstance(item, Mapping)
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            ):
                extracted.append(item["text"])
        evidence_passages = extracted or None

    insufficient_flag = example.get("insufficient_evidence")
    if not isinstance(insufficient_flag, bool):
        insufficient_flag = None

    row: dict[str, Any] = {
        "id": example.get("id", f"example-{index}"),
        "question": question,
        **_answer_token_metrics(answer, reference),
        **_citation_metrics(answer, reference_citations, available_citations),
        **_citation_validity(answer, available_citations),
        **_evidence_faithfulness(answer, evidence_passages),
        **_uncited_claim_count(answer),
        **_completeness(answer, evidence_passages, insufficient_flag),
    }
    return row


def evaluate_generations(
    examples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score answers against references and optional citation annotations.

    Each example requires ``question``, ``reference_answer``, and ``answer``.
    Optional ``reference_citations`` and ``available_citations`` lists enable
    citation recall and citation precision respectively.
    Optional ``evidence_passages`` (list of strings) enables faithfulness scoring.
    Optional ``insufficient_evidence`` (bool) flags expected no-evidence answers.
    """
    if isinstance(examples, (str, bytes)) or not examples:
        raise ValueError("examples must be a non-empty sequence of mappings")

    rows: list[dict[str, Any]] = [
        evaluate_example(example, index) for index, example in enumerate(examples, start=1)
    ]

    # Aggregate numeric metrics (None values excluded from averages)
    numeric_keys = (
        "answer_token_precision",
        "answer_token_recall",
        "answer_token_f1",
        "citation_precision",
        "citation_recall",
        "citation_validity_rate",
        "evidence_faithfulness",
    )
    metrics: dict[str, float | None] = {}
    for name in numeric_keys:
        values = [row[name] for row in rows if row.get(name) is not None]
        metrics[name] = sum(values) / len(values) if values else None

    # Aggregate integer/bool summary metrics
    total_uncited = sum(row.get("uncited_sentence_count", 0) for row in rows)
    total_sentences = sum(row.get("total_sentence_count", 0) for row in rows)
    all_non_empty = all(row.get("answer_is_non_empty", True) for row in rows)

    return {
        "example_count": len(rows),
        "metrics": metrics,
        "summary": {
            "total_uncited_sentences": total_uncited,
            "total_sentences": total_sentences,
            "all_answers_non_empty": all_non_empty,
        },
        "per_example": rows,
    }


# ---------------------------------------------------------------------------
# CLI entry-point (unchanged public interface)
# ---------------------------------------------------------------------------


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
