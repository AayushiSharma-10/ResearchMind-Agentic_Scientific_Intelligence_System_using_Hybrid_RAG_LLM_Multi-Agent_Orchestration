"""P3 | M1: transparent, model-free first-pass planner and query decomposition.

The planner does not claim semantic reasoning. It creates deterministic search
facets for comparison, cause/effect, and multi-part questions, and always keeps
the original question as a retrieval query for coverage.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from researchmind.retrieval.rrf import reciprocal_rank_fusion

_SPLIT = re.compile(r"\s+(?:and|while|whereas|versus|vs\.?|compared with|compare(?:d)? to)\s+", re.I)
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class QueryPlan:
    original_query: str
    intent: str
    sub_queries: tuple[str, ...]
    method: str = "rules-v1"

    def to_dict(self) -> dict[str, object]:
        """Return JSON-friendly fields matching a graph planner state contract."""
        return {
            **asdict(self),
            "query": self.original_query,
            "sub_queries": list(self.sub_queries),
        }


class QueryRetriever(Protocol):
    """Retriever interface used by the planner hand-off helper."""

    def retrieve(self, query: str, k: int = 10) -> list[dict[str, Any]]: ...


def plan_query(question: str, *, max_sub_queries: int = 4) -> QueryPlan:
    """Normalize a question and split explicit multi-aspect/comparison clauses."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if isinstance(max_sub_queries, bool) or not isinstance(max_sub_queries, int) or max_sub_queries < 1:
        raise ValueError("max_sub_queries must be a positive integer")

    original = _SPACE.sub(" ", question).strip()
    clauses = [_SPACE.sub(" ", part).strip(" ,?.;:") for part in _SPLIT.split(original)]
    clauses = [part for part in clauses if len(part) >= 3]
    comparison = bool(re.search(r"\b(compare|versus|vs\.?|compared with|compared to)\b", original, re.I))
    intent = "comparison" if comparison else ("multi_aspect" if len(clauses) > 1 else "lookup")

    # The complete question is always retained; clauses add focused retrieval paths.
    candidates = [original, *clauses]
    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return QueryPlan(original, intent, tuple(unique[:max_sub_queries]))


def retrieve_planned(
    question: str,
    retriever: QueryRetriever,
    *,
    k: int = 10,
    max_sub_queries: int = 4,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Run planned subqueries and fuse them into a single, traceable result list.

    This function can hand its ``plan`` object directly to a graph node that
    consumes ``query`` and ``sub_queries`` and keeps decomposition out of the
    retrieval implementation.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    plan = plan_query(question, max_sub_queries=max_sub_queries)
    rankings: dict[str, list[dict[str, Any]]] = {}
    for index, sub_query in enumerate(plan.sub_queries, start=1):
        results = retriever.retrieve(sub_query, k)
        rankings[f"sub_query_{index}"] = [dict(row) for row in results]
    fused = reciprocal_rank_fusion(rankings, k=rrf_k, limit=k)
    passages = [
        {**row, "score": row["fusion_score"], "rank": rank, "source": "planned_hybrid"}
        for rank, row in enumerate(fused, start=1)
    ]
    return {"plan": plan.to_dict(), "passages": passages}
