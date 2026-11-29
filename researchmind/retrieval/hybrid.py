"""P2 | M1: combine BM25 and dense results using reciprocal-rank fusion.

This module depends only on the retriever ``search(query, k)`` interface. It can
therefore use Member 2's BM25 and FAISS implementations without importing their
optional model dependencies at module load time.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from researchmind.retrieval.rrf import reciprocal_rank_fusion


class SearchBackend(Protocol):
    """Minimum search contract implemented by the sparse and dense backends."""

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]: ...


def _chunk_id(result: Mapping[str, Any]) -> str:
    """Use the ingestion chunk ID, or derive a stable key for legacy records."""
    existing = result.get("chunk_id")
    if isinstance(existing, str) and existing.strip():
        return existing

    paper_id = result.get("arxiv_id", result.get("paper_id"))
    if not isinstance(paper_id, str) or not paper_id.strip():
        raise ValueError("retrieval result needs a chunk_id or non-empty paper ID")
    index = result.get("chunk_index")
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        return f"{paper_id}::chunk-{index:04d}"
    text = result.get("text")
    if not isinstance(text, str):
        raise ValueError("retrieval result without chunk_id needs string text")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{paper_id}::sha256:{digest}"


class HybridRetriever:
    """Retrieve candidate chunks from both indexes and rank them with RRF.

    Both backends must return most-relevant-first records with chunk text and a
    paper ID. RRF ignores incomparable score scales and uses list positions.
    """

    def __init__(
        self,
        sparse_retriever: SearchBackend,
        dense_retriever: SearchBackend,
        *,
        candidate_k: int = 50,
        rrf_k: int = 60,
    ) -> None:
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k < 1:
            raise ValueError("candidate_k must be a positive integer")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 0:
            raise ValueError("rrf_k must be a non-negative integer")
        self.sparse_retriever = sparse_retriever
        self.dense_retriever = dense_retriever
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """Return the top-k fused chunks with stable IDs and citation metadata."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not query.strip() or k == 0:
            return []

        sparse_rows = self.sparse_retriever.search(query, self.candidate_k)
        dense_rows = self.dense_retriever.search(query, self.candidate_k)
        rankings = {
            "bm25": self._normalize(sparse_rows, "bm25"),
            "dense": self._normalize(dense_rows, "dense"),
        }
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, limit=k)

        # Keep source-native scores for debugging while exposing the comparable
        # fusion score as the single downstream score.
        source_scores: dict[str, dict[str, float]] = {}
        for source, rows in rankings.items():
            for row in rows:
                score = row.get("score")
                if isinstance(score, (int, float)) and not isinstance(score, bool):
                    numeric_score = float(score)
                    if math.isfinite(numeric_score):
                        source_scores.setdefault(row["chunk_id"], {})[source] = numeric_score

        return [
            {
                **row,
                "source_scores": source_scores.get(row["chunk_id"], {}),
                "score": row["fusion_score"],
                "rank": rank,
                "source": "hybrid",
            }
            for rank, row in enumerate(fused, start=1)
        ]

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """Alias matching the individual retriever search interface."""
        return self.retrieve(query, k)

    @staticmethod
    def _normalize(rows: Sequence[Mapping[str, Any]], source: str) -> list[dict[str, Any]]:
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise ValueError(f"{source} backend must return a sequence of result mappings")
        normalized: list[dict[str, Any]] = []
        for position, row in enumerate(rows, start=1):
            if not isinstance(row, Mapping):
                raise ValueError(f"{source} result {position} must be a mapping")
            result = dict(row)
            result["chunk_id"] = _chunk_id(result)
            paper_id = result.get("arxiv_id", result.get("paper_id"))
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise ValueError(f"{source} result {position} needs a non-empty paper ID")
            result["arxiv_id"] = paper_id
            if not isinstance(result.get("text"), str):
                raise ValueError(f"{source} result {position} needs string text")
            normalized.append(result)
        return normalized
