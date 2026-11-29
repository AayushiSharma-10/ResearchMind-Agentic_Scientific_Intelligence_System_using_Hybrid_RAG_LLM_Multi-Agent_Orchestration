"""P4 | M1: paper-level retrieval metrics and BM25/hybrid evaluation helpers.

Metrics operate on paper IDs (deduplicated results) to align with the current
five gold queries. RRF itself operates on chunk IDs; callers should aggregate
fused chunks to unique paper IDs before scoring.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

Retriever = Callable[[str, int], Sequence[str | Mapping[str, Any]]]


def _ids(results: Sequence[str | Mapping[str, Any]], id_field: str) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for row in results:
        value = row if isinstance(row, str) else row.get(id_field)
        if value is None:
            raise ValueError(f"retrieval result is missing {id_field!r}")
        identifier = str(value)
        if identifier not in seen:
            seen.add(identifier)
            output.append(identifier)
    return output


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Relevant unique results in the first k slots divided by k (including misses)."""
    _validate_k(k)
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")
    return sum(item in relevant_ids for item in ranked_ids[:k]) / k if k else 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Relevant unique results in the first k slots divided by all known relevant IDs."""
    _validate_k(k)
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")
    return sum(item in relevant_ids for item in ranked_ids[:k]) / len(relevant_ids)


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")


def evaluate_ranker(
    queries: Sequence[Mapping[str, Any]],
    retrieve: Retriever,
    *,
    k: int = 10,
    result_id_field: str = "arxiv_id",
) -> dict[str, Any]:
    """Score a retriever and return per-query and macro-average P@K/R@K."""
    _validate_k(k)
    if not queries:
        raise ValueError("queries must not be empty")
    rows: list[dict[str, Any]] = []
    for index, query in enumerate(queries):
        question, relevant = query.get("question"), query.get("relevant_arxiv_ids")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"query {index} needs a non-empty question")
        if not isinstance(relevant, list) or not relevant or not all(isinstance(x, str) for x in relevant):
            raise ValueError(f"query {index} needs non-empty relevant_arxiv_ids")
        ranked = _ids(retrieve(question, k), result_id_field)
        relevant_set = set(relevant)
        rows.append({
            "id": query.get("id", f"q{index + 1}"), "question": question,
            "relevant_count": len(relevant_set), "retrieved": ranked[:k],
            f"precision@{k}": precision_at_k(ranked, relevant_set, k),
            f"recall@{k}": recall_at_k(ranked, relevant_set, k),
        })
    metrics = {
        metric: sum(row[metric] for row in rows) / len(rows)
        for metric in (f"precision@{k}", f"recall@{k}")
    }
    return {"query_count": len(rows), "k": k, "metrics": metrics, "per_query": rows}


def evaluate_bm25_baseline(
    data_root: str | Path = "data", *, k: int = 10,
) -> dict[str, Any]:
    """Evaluate the project's existing BM25 implementation without editing it."""
    try:
        from researchmind.evaluate import BM25, tokenize
    except ImportError:
        # Full team layout stores this baseline under researchmind.evaluation.
        from researchmind.evaluation.retrieval_eval import BM25, tokenize
    from researchmind.io_utils import read_jsonl

    root = Path(data_root)
    chunks = read_jsonl(root / "processed" / "chunks.jsonl")
    queries_path = root / "evaluation" / "queries.json"
    if not chunks:
        raise FileNotFoundError(f"No chunks found under {root / 'processed'}")
    if not queries_path.is_file():
        raise FileNotFoundError(f"No labeled queries found at {queries_path}")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    if not isinstance(queries, list):
        raise ValueError("queries.json must contain a JSON list")
    model = BM25([tokenize(row["text"]) for row in chunks])

    def retrieve(question: str, count: int) -> list[str]:
        scores = model.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda idx: (-float(scores[idx]), idx))
        result: list[str] = []
        seen: set[str] = set()
        for idx in order:
            paper = str(chunks[idx]["arxiv_id"])
            if paper not in seen:
                seen.add(paper)
                result.append(paper)
            if len(result) == count:
                break
        return result

    report = evaluate_ranker(queries, retrieve, k=k)
    report.update({"method": "existing-project-bm25-baseline", "chunk_count": len(chunks)})
    output = root / "evaluation" / "member1_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(output)
    return report


def evaluate_hybrid(
    data_root: str | Path,
    hybrid_retriever: Any,
    *,
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate Member 2's integrated hybrid retriever without owning its code.

    The supplied object must implement ``retrieve(query, k)`` and return ranked
    paper records with ``arxiv_id``. This lets Member 1 evaluate the M2 component
    without replacing or duplicating its hybrid implementation.
    """
    root = Path(data_root)
    queries_path = root / "evaluation" / "queries.json"
    if not queries_path.is_file():
        raise FileNotFoundError(f"No labeled queries found at {queries_path}")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not queries:
        raise ValueError("queries.json must contain a non-empty JSON list")

    if not callable(getattr(hybrid_retriever, "retrieve", None)):
        raise TypeError("hybrid_retriever must implement retrieve(query, k)")
    report = evaluate_ranker(queries, hybrid_retriever.retrieve, k=k)
    report.update({
        "method": "hybrid-rrf",
        "fusion": {"algorithm": "reciprocal-rank-fusion"},
    })
    output = root / "evaluation" / "member1_hybrid_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(output)
    return report


def compare_rankers(
    queries: Sequence[Mapping[str, Any]], rankers: Mapping[str, Retriever], *, k: int = 10,
) -> dict[str, Any]:
    """Run the same fixed judgments through multiple methods for fair comparison."""
    if not rankers:
        raise ValueError("at least one ranker is required")
    return {name: evaluate_ranker(queries, retrieve, k=k) for name, retrieve in rankers.items()}


def main() -> None:
    """Run the current corpus BM25 baseline without overwriting team results."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", help="Project data directory")
    parser.add_argument("-k", "--k", type=int, default=10, help="Evaluation cutoff")
    args = parser.parse_args()
    report = evaluate_bm25_baseline(args.data, k=args.k)
    print(f"BM25 metrics: {report['metrics']}")
    print(f"Report: {report['output_path']}")


if __name__ == "__main__":
    main()
