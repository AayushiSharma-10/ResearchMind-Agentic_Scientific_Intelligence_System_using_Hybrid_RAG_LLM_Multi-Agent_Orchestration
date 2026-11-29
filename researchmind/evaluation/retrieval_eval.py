from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from researchmind.io_utils import read_jsonl


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())


class BM25:
    """Small Okapi BM25 implementation, avoiding an extra runtime dependency."""
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, corpus)) / max(len(corpus), 1)
        self.doc_freq: dict[str, int] = {}
        self.term_freqs = []
        for document in corpus:
            frequencies: dict[str, int] = {}
            for term in document:
                frequencies[term] = frequencies.get(term, 0) + 1
            self.term_freqs.append(frequencies)
            for term in frequencies:
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

    def get_scores(self, query: list[str]) -> list[float]:
        scores = [0.0] * len(self.corpus)
        n = len(self.corpus)
        for term in query:
            df = self.doc_freq.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for idx, frequencies in enumerate(self.term_freqs):
                tf = frequencies.get(term, 0)
                if tf:
                    length_norm = 1 - self.b + self.b * len(self.corpus[idx]) / max(self.avgdl, 1)
                    scores[idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        return scores


def average_precision(ranked_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, paper_id in enumerate(ranked_ids, start=1):
        if paper_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    dcg = sum((1 / math.log2(rank + 1)) for rank, pid in enumerate(ranked_ids[:k], 1) if pid in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(root: Path = Path("data"), k: int = 10) -> dict:
    chunks = read_jsonl(root / "processed" / "chunks.jsonl")
    queries_path = root / "evaluation" / "queries.json"
    queries = json.loads(queries_path.read_text(encoding="utf-8")) if queries_path.exists() else []
    if not chunks:
        raise FileNotFoundError("No chunks found. Run `python -m researchmind process` first.")
    if not queries:
        raise FileNotFoundError(f"No labeled queries found at {queries_path}.")

    corpus = [tokenize(row["text"]) for row in chunks]
    model = BM25(corpus)
    detail = []
    for query in queries:
        scores = model.get_scores(tokenize(query["question"]))
        order = sorted(range(len(scores)), key=lambda idx: float(scores[idx]), reverse=True)
        ranked = []
        seen = set()
        for index in order:
            paper_id = chunks[index]["arxiv_id"]
            if paper_id not in seen:
                ranked.append(paper_id)
                seen.add(paper_id)
            if len(ranked) >= k:
                break
        relevant = set(query["relevant_arxiv_ids"])
        hits_at_k = sum(pid in relevant for pid in ranked[:k])
        first = next((i for i, pid in enumerate(ranked, 1) if pid in relevant), None)
        detail.append({"query_id": query["id"], "question": query["question"],
                       "relevant_count": len(relevant), "retrieved": ranked[:k],
                       f"recall@{k}": hits_at_k / len(relevant) if relevant else 0.0,
                       "mrr": 1 / first if first else 0.0,
                       f"ndcg@{k}": ndcg_at_k(ranked, relevant, k),
                       "average_precision": average_precision(ranked, relevant)})
    n = len(detail)
    metrics = {name: sum(row[name] for row in detail) / n if n else 0.0 for name in
               (f"recall@{k}", "mrr", f"ndcg@{k}", "average_precision")}
    result = {"method": "BM25Okapi", "k": k, "query_count": n,
              "chunk_count": len(chunks), "metrics": metrics, "per_query": detail}
    output = root / "evaluation" / "results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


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


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Relevant unique results in the first k slots divided by k."""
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
        if not isinstance(relevant, list) or not relevant or not all(
            isinstance(item, str) for item in relevant
        ):
            raise ValueError(f"query {index} needs non-empty relevant_arxiv_ids")
        ranked = _ids(retrieve(question, k), result_id_field)
        relevant_set = set(relevant)
        rows.append({
            "id": query.get("id", f"q{index + 1}"),
            "question": question,
            "relevant_count": len(relevant_set),
            "retrieved": ranked[:k],
            f"precision@{k}": precision_at_k(ranked, relevant_set, k),
            f"recall@{k}": recall_at_k(ranked, relevant_set, k),
        })
    metrics = {
        metric: sum(row[metric] for row in rows) / len(rows)
        for metric in (f"precision@{k}", f"recall@{k}")
    }
    return {"query_count": len(rows), "k": k, "metrics": metrics, "per_query": rows}


def evaluate_bm25_baseline(data_root: str | Path = "data", *, k: int = 10) -> dict[str, Any]:
    """Evaluate the project's BM25 implementation without overwriting team results."""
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
    """Evaluate an integrated retriever implementing ``retrieve(query, k)``."""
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
    report.update({"method": "hybrid-rrf", "fusion": {"algorithm": "reciprocal-rank-fusion"}})
    output = root / "evaluation" / "member1_hybrid_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(output)
    return report


def compare_rankers(
    queries: Sequence[Mapping[str, Any]],
    rankers: Mapping[str, Retriever],
    *,
    k: int = 10,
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
