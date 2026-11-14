from __future__ import annotations

import json
import math
import re
from pathlib import Path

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
