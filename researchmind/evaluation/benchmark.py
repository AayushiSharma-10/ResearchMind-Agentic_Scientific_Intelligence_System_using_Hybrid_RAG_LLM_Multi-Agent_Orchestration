"""Run and score the integrated retrieval-and-generation pipeline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from researchmind.evaluation.generation_eval import evaluate_generations
from researchmind.evaluation.retrieval_eval import evaluate_ranker

PipelineRunner = Callable[[str], Mapping[str, Any]]


def _validate_cutoff(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
        raise ValueError("k must be an integer from 1 through 20")


class _RecordedResults:
    """Replay pipeline evidence in the same order used by evaluate_ranker."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self._rows = iter(rows)

    def retrieve(
        self, question: str, k: int
    ) -> Sequence[str | Mapping[str, Any]]:
        try:
            row = next(self._rows)
        except StopIteration as exc:
            raise RuntimeError("retrieval evaluator requested an unexpected query") from exc
        if row["question"] != question:
            raise RuntimeError("retrieval evaluator query order changed")
        return row["evidence"][:k]


def _validate_examples(examples: Sequence[Mapping[str, Any]]) -> None:
    if isinstance(examples, (str, bytes)) or not examples:
        raise ValueError("examples must be a non-empty sequence of mappings")
    for index, example in enumerate(examples, start=1):
        if not isinstance(example, Mapping):
            raise TypeError(f"example {index} must be a mapping")
        question = example.get("question")
        reference = example.get("reference_answer")
        relevant = example.get("relevant_arxiv_ids")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"example {index} needs a non-empty question")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"example {index} needs a non-empty reference_answer")
        if not isinstance(relevant, list) or not relevant or not all(
            isinstance(item, str) and item.strip() for item in relevant
        ):
            raise ValueError(
                f"example {index} needs non-empty relevant_arxiv_ids"
            )
        citations = example.get("reference_citations")
        if citations is not None and (
            not isinstance(citations, list)
            or not all(isinstance(item, str) and item.strip() for item in citations)
        ):
            raise ValueError(
                f"example {index} reference_citations must be a list of non-empty strings"
            )


def run_benchmark(
    examples: Sequence[Mapping[str, Any]],
    run_query: PipelineRunner,
    *,
    k: int = 10,
) -> dict[str, Any]:
    """Run each labeled question and combine retrieval and generation metrics."""
    _validate_examples(examples)
    _validate_cutoff(k)
    if not callable(run_query):
        raise TypeError("run_query must be callable")

    records: list[dict[str, Any]] = []
    generation_examples: list[dict[str, Any]] = []
    for index, example in enumerate(examples, start=1):
        question = str(example["question"]).strip()
        result = run_query(question)
        if not isinstance(result, Mapping):
            raise TypeError(f"pipeline result for example {index} must be a mapping")
        answer = result.get("answer", result.get("final_answer"))
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"pipeline result for example {index} has no answer")
        evidence = result.get("evidence", result.get("passages", []))
        if not isinstance(evidence, list):
            raise TypeError(f"pipeline evidence for example {index} must be a list")
        normalized_evidence: list[dict[str, Any]] = []
        available_citations: list[str] = []
        for evidence_index, item in enumerate(evidence, start=1):
            if not isinstance(item, Mapping):
                raise TypeError(
                    f"evidence item {evidence_index} for example {index} must be a mapping"
                )
            paper_id = item.get("arxiv_id", item.get("paper_id"))
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise ValueError(
                    f"evidence item {evidence_index} for example {index} needs an arxiv_id"
                )
            normalized = dict(item)
            normalized["arxiv_id"] = paper_id
            normalized_evidence.append(normalized)
            citation_id = item.get("citation_id")
            available_citations.append(
                citation_id if isinstance(citation_id, str) and citation_id.strip()
                else f"[{evidence_index}]"
            )

        record_id = example.get("id", f"example-{index}")
        records.append(
            {
                "id": record_id,
                "question": question,
                "answer": answer.strip(),
                "evidence": normalized_evidence,
                "claim_verification": result.get("claim_verification"),
                "timings": result.get("timings"),
                "relevant_arxiv_ids": list(example["relevant_arxiv_ids"]),
            }
        )
        generation_example = {
            "id": record_id,
            "question": question,
            "reference_answer": example["reference_answer"],
            "answer": answer,
            "available_citations": available_citations,
        }
        if "reference_citations" in example:
            generation_example["reference_citations"] = example["reference_citations"]
        generation_examples.append(generation_example)

    retrieval_queries = [
        {
            "id": row["id"],
            "question": row["question"],
            "relevant_arxiv_ids": row["relevant_arxiv_ids"],
        }
        for row in records
    ]
    retrieval_report = evaluate_ranker(
        retrieval_queries,
        _RecordedResults(records).retrieve,
        k=k,
    )
    generation_report = evaluate_generations(generation_examples)

    per_query = []
    for index, record in enumerate(records):
        per_query.append(
            {
                "id": record["id"],
                "question": record["question"],
                "answer": record["answer"],
                "retrieved_arxiv_ids": retrieval_report["per_query"][index][
                    "retrieved"
                ],
                "claim_verification": record["claim_verification"],
                "timings": record["timings"],
                "retrieval_metrics": retrieval_report["per_query"][index],
                "generation_metrics": generation_report["per_example"][index],
            }
        )

    return {
        "method": "integrated-retrieval-generation",
        "k": k,
        "query_count": len(records),
        "retrieval": retrieval_report["metrics"],
        "generation": generation_report["metrics"],
        "per_query": per_query,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run an end-to-end benchmark with the configured local API services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file containing benchmark examples")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    parser.add_argument("-k", "--k", type=int, default=10, help="Evidence cutoff (1-20)")
    parser.add_argument(
        "--mode",
        choices=("hybrid", "bm25", "dense"),
        default="hybrid",
        help="Retrieval mode",
    )
    args = parser.parse_args(argv)
    examples = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(examples, list):
        raise TypeError("input JSON must contain a list of benchmark examples")
    _validate_examples(examples)
    _validate_cutoff(args.k)

    from researchmind.api.services import ApiServices

    services = ApiServices()
    services.initialize()
    if not services.models_loaded:
        raise RuntimeError(
            "The local workflow, GGUF, embedding, and reranker models must be ready"
        )
    if services.bm25 is None and services.faiss is None:
        raise RuntimeError("No corpus indexes are loaded; build the BM25 or FAISS index")

    report = run_benchmark(
        examples,
        lambda question: services.run_pipeline(
            question,
            {"mode": args.mode, "top_k": args.k},
        ),
        k=args.k,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()