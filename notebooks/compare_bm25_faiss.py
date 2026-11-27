"""Compare BM25 and FAISS on the paper-level labeled evaluation queries."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from researchmind.io_utils import read_jsonl
from researchmind.retrieval.embeddings import Embedder
from researchmind.retrieval.faiss_store import FaissRetriever

# If Member 1 renames evaluate.py, change this one import line.
from researchmind.evaluation.retrieval_eval import BM25, average_precision, ndcg_at_k, tokenize

LOGGER = logging.getLogger(__name__)
_STOPWORDS = frozenset(
    "a an and are as at be but by for from how in is it of on or the to what "
    "which with".split()
)


def _paper_ids(rows: list[dict[str, Any]]) -> list[str]:
    """Extract unique paper IDs in result order."""
    paper_ids = []
    seen: set[str] = set()
    for row in rows:
        paper_id = str(row["arxiv_id"])
        if paper_id not in seen:
            paper_ids.append(paper_id)
            seen.add(paper_id)
    return paper_ids


def _metrics(
    ranked_ids: list[str], relevant: set[str], k: int
) -> dict[str, float]:
    limited = ranked_ids[:k]
    first_relevant = next(
        (rank for rank, paper_id in enumerate(limited, start=1) if paper_id in relevant),
        None,
    )
    return {
        f"recall@{k}": (
            sum(paper_id in relevant for paper_id in limited) / len(relevant)
            if relevant
            else 0.0
        ),
        "mrr": 1.0 / first_relevant if first_relevant else 0.0,
        f"ndcg@{k}": ndcg_at_k(limited, relevant, k),
        "map": average_precision(limited, relevant),
    }


def _bm25_search(
    question: str, chunks: list[dict[str, Any]], model: BM25, k: int
) -> list[dict[str, Any]]:
    """Return BM25's top-k distinct papers, preserving source chunk records."""
    scores = model.get_scores(tokenize(question))
    order = sorted(
        range(len(scores)),
        key=lambda index: float(scores[index]),
        reverse=True,
    )
    results = []
    seen: set[str] = set()
    for index in order:
        paper_id = str(chunks[index]["arxiv_id"])
        if paper_id not in seen:
            results.append(chunks[index])
            seen.add(paper_id)
        if len(results) >= k:
            break
    return results


def compare(root: Path = Path("data"), k: int = 10) -> dict[str, Any]:
    """Run both retrievers and report shared paper-level metrics and timings."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    chunks = read_jsonl(root / "processed" / "chunks.jsonl")
    queries_path = root / "evaluation" / "queries.json"
    if not chunks:
        raise FileNotFoundError(f"No chunks found at {root / 'processed' / 'chunks.jsonl'}")
    if not queries_path.is_file():
        raise FileNotFoundError(f"No labeled queries found at {queries_path}")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    if not queries:
        raise ValueError(f"No labeled queries found at {queries_path}")

    bm25 = BM25([tokenize(str(row["text"])) for row in chunks])
    dense = FaissRetriever(embedder=Embedder())
    build_start = time.perf_counter()
    dense.build(chunks)
    faiss_build_seconds = time.perf_counter() - build_start

    details = []
    totals: dict[str, dict[str, float]] = {
        "bm25": {},
        "faiss": {},
    }
    examples = []
    for query in queries:
        question = str(query["question"])
        relevant = set(query["relevant_arxiv_ids"])

        started = time.perf_counter()
        sparse_rows = _bm25_search(question, chunks, bm25, k)
        bm25_seconds = time.perf_counter() - started

        started = time.perf_counter()
        dense_rows = dense.search_papers(question, k=k)
        faiss_seconds = time.perf_counter() - started

        sparse_ids = _paper_ids(sparse_rows)
        dense_ids = _paper_ids(dense_rows)
        sparse_metrics = _metrics(sparse_ids, relevant, k)
        dense_metrics = _metrics(dense_ids, relevant, k)
        for name, value in sparse_metrics.items():
            totals["bm25"][name] = totals["bm25"].get(name, 0.0) + value
        for name, value in dense_metrics.items():
            totals["faiss"][name] = totals["faiss"].get(name, 0.0) + value
        details.append(
            {
                "query_id": query.get("id"),
                "question": question,
                "relevant_arxiv_ids": sorted(relevant),
                "bm25": {
                    "paper_ids": sparse_ids,
                    "metrics": sparse_metrics,
                    "seconds": bm25_seconds,
                },
                "faiss": {
                    "paper_ids": dense_ids,
                    "metrics": dense_metrics,
                    "seconds": faiss_seconds,
                },
            }
        )
        relevant_text = " ".join(
            str(chunk["text"])
            for chunk in chunks
            if str(chunk["arxiv_id"]) in relevant
        )
        query_terms = set(tokenize(question)) - _STOPWORDS
        relevant_terms = set(tokenize(relevant_text)) - _STOPWORDS
        exact_term_overlap = bool(query_terms.intersection(relevant_terms))
        kind = (
            "exact-term overlap"
            if exact_term_overlap
            else "paraphrase / no exact relevant-chunk terms"
        )
        if len(examples) < 4 or not any(row["kind"] == kind for row in examples):
            examples.append(
                {
                    "kind": kind,
                    "question": question,
                    "bm25_top": sparse_ids[:3],
                    "faiss_top": dense_ids[:3],
                    "bm25_seconds": bm25_seconds,
                    "faiss_seconds": faiss_seconds,
                }
            )

    paraphrase_query = (
        "How can a system determine which supplied passages actually influenced "
        "its response?"
    )
    started = time.perf_counter()
    paraphrase_bm25 = _bm25_search(paraphrase_query, chunks, bm25, k)
    paraphrase_bm25_seconds = time.perf_counter() - started
    started = time.perf_counter()
    paraphrase_faiss = dense.search_papers(paraphrase_query, k=k)
    paraphrase_faiss_seconds = time.perf_counter() - started
    examples.append(
        {
            "kind": "handwritten paraphrase demo (unscored)",
            "question": paraphrase_query,
            "bm25_top": _paper_ids(paraphrase_bm25)[:3],
            "faiss_top": _paper_ids(paraphrase_faiss)[:3],
            "bm25_seconds": paraphrase_bm25_seconds,
            "faiss_seconds": paraphrase_faiss_seconds,
        }
    )

    query_count = len(queries)
    averaged = {
        method: {
            metric: value / query_count for metric, value in method_totals.items()
        }
        for method, method_totals in totals.items()
    }
    LOGGER.info("FAISS build took %.3f seconds", faiss_build_seconds)
    print(f"FAISS build time: {faiss_build_seconds:.3f}s")
    mean_bm25_seconds = sum(row["bm25"]["seconds"] for row in details) / query_count
    mean_faiss_seconds = sum(row["faiss"]["seconds"] for row in details) / query_count
    print(
        f"Mean query latency: BM25 {mean_bm25_seconds:.4f}s | "
        f"FAISS {mean_faiss_seconds:.4f}s"
    )
    print(f"\nPaper-level metrics (k={k}, queries={query_count})")
    print(f"{'Metric':<14}{'BM25':>12}{'FAISS':>12}")
    for metric in (f"recall@{k}", "mrr", f"ndcg@{k}", "map"):
        print(
            f"{metric:<14}{averaged['bm25'][metric]:>12.4f}"
            f"{averaged['faiss'][metric]:>12.4f}"
        )
    print("\nSide-by-side examples (exact terms and an unscored paraphrase demo):")
    for example in examples:
        print(
            f"\n[{example['kind']}] {example['question']}\n"
            f"  BM25: {example['bm25_top']} ({example['bm25_seconds']:.4f}s)\n"
            f"  FAISS: {example['faiss_top']} ({example['faiss_seconds']:.4f}s)"
        )
    return {
        "k": k,
        "query_count": query_count,
        "faiss_build_seconds": faiss_build_seconds,
        "metrics": averaged,
        "per_query": details,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    compare(args.data_dir, args.k)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
