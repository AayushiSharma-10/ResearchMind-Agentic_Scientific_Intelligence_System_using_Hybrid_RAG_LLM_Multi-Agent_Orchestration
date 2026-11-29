"""Member 1 | Part 2: rank fusion that combines independently ranked result lists.

This module intentionally accepts generic result records so it can be connected to
Member 2's BM25 and embedding retrievers without modifying their implementations.
"""

from __future__ import annotations

import math
import hashlib
from collections.abc import Hashable, Mapping, Sequence
from typing import Any, Protocol


class SearchBackend(Protocol):
    """The small common surface used by Member 2 sparse and dense retrievers."""

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]: ...


def _chunk_identity(row: Mapping[str, Any]) -> str:
    """Resolve the stable chunk key shared by the project's retrieval outputs."""
    value = row.get("chunk_id")
    if isinstance(value, str) and value.strip():
        return value
    paper_id = row.get("arxiv_id", row.get("paper_id"))
    if paper_id is None:
        raise ValueError("retriever result requires chunk_id or paper ID")
    index = row.get("chunk_index")
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        return f"{paper_id}::chunk-{index:04d}"
    text = row.get("text")
    if not isinstance(text, str):
        raise ValueError("retriever result without chunk_id requires string text")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{paper_id}::sha256:{digest}"


class HybridRetriever:
    """Fuse sparse and dense search results with reciprocal rank fusion.

    The retrievers are injected so this Member 1 module stays independent of
    Member 2's optional model/index dependencies and can be tested in isolation.
    Both backends must return most-relevant-first mappings with chunk metadata.
    """

    def __init__(
        self,
        sparse: SearchBackend,
        dense: SearchBackend,
        *,
        candidate_k: int = 50,
        rrf_k: int = 60,
    ) -> None:
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k < 1:
            raise ValueError("candidate_k must be a positive integer")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 0:
            raise ValueError("rrf_k must be a non-negative integer")
        self.sparse = sparse
        self.dense = dense
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """Return top-k fused chunks in the shape expected by Retriever Agent."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not query.strip() or k == 0:
            return []

        sparse_rows = self.sparse.search(query, self.candidate_k)
        dense_rows = self.dense.search(query, self.candidate_k)
        if not isinstance(sparse_rows, Sequence) or isinstance(sparse_rows, (str, bytes)):
            raise ValueError("sparse search must return a sequence of result mappings")
        if not isinstance(dense_rows, Sequence) or isinstance(dense_rows, (str, bytes)):
            raise ValueError("dense search must return a sequence of result mappings")

        rankings: dict[str, list[dict[str, Any]]] = {}
        for source, rows in (("bm25", sparse_rows), ("dense", dense_rows)):
            normalized: list[dict[str, Any]] = []
            for rank, row in enumerate(rows, start=1):
                if not isinstance(row, Mapping):
                    raise ValueError(f"{source} result {rank} must be a mapping")
                result = dict(row)
                result["chunk_id"] = _chunk_identity(result)
                paper_id = result.get("arxiv_id", result.get("paper_id"))
                if not isinstance(paper_id, str) or not paper_id.strip():
                    raise ValueError(f"{source} result {rank} needs a non-empty paper ID")
                result["arxiv_id"] = paper_id
                normalized.append(result)
            rankings[source] = normalized

        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, limit=k)
        return [
            {
                **row,
                "score": row["fusion_score"],
                "rank": rank,
                "source": "hybrid",
            }
            for rank, row in enumerate(fused, start=1)
        ]

    # Alias used by the Retriever Agent protocol in the ZIP's existing code.
    def retrieve(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        return self.search(query, k)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    k: int = 60,
    limit: int | None = None,
    id_field: str = "chunk_id",
) -> list[dict[str, Any]]:
    """Fuse ranked records with RRF; duplicates within one list count only once.

    Contribution is ``1 / (k + rank)`` using one-based ranks. Original record
    metadata is retained from its first occurrence, with source ranks and the
    final fusion score attached for inspection and reproducible evaluation.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a non-negative integer or None")

    fused: dict[Hashable, dict[str, Any]] = {}
    for source, results in rankings.items():
        if not isinstance(source, str) or not source.strip():
            raise ValueError("ranking source names must be non-empty strings")
        seen: set[Hashable] = set()
        for rank, result in enumerate(results, start=1):
            if not isinstance(result, Mapping):
                raise ValueError(f"result at {source}[{rank - 1}] must be a mapping")
            identity = result.get(id_field)
            if not isinstance(identity, Hashable) or identity is None or identity == "":
                raise ValueError(f"result at {source}[{rank - 1}] needs {id_field!r}")
            if identity in seen:
                continue
            seen.add(identity)
            row = fused.setdefault(identity, {**dict(result), "fusion_score": 0.0, "source_ranks": {}})
            row["fusion_score"] += 1.0 / (k + rank)
            row["source_ranks"][source] = rank

    ordered = sorted(fused.values(), key=lambda row: (-row["fusion_score"], str(row[id_field])))
    return ordered if limit is None else ordered[:limit]


def validate_ranked_results(results: Sequence[Mapping[str, Any]]) -> None:
    """Fail early on malformed scores/ranks at a retriever integration boundary."""
    for index, row in enumerate(results):
        score, rank = row.get("score"), row.get("rank")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"result {index} has a missing or non-finite score")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(f"result {index} has an invalid one-based rank")
