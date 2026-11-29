"""P2 | M1: reciprocal-rank fusion for sparse and dense result lists.

This module intentionally accepts generic result records so it can be connected to
Member 2's BM25 and embedding retrievers without modifying their implementations.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Any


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
