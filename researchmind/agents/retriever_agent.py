# Part 3 | Owner: Member 2 | Module: Retriever agent
"""LangGraph-compatible retrieval node with bounded evidence refresh rounds."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from researchmind.config import (
    CANDIDATES_K,
    FINAL_K,
    MAX_RETRIEVAL_ROUNDS,
    MIN_EVIDENCE_PASSAGES,
    MIN_EVIDENCE_SCORE,
)

LOGGER = logging.getLogger(__name__)

_MIN_QUERY_LENGTH = 3


class Retriever(Protocol):
    """Interface implemented by the hybrid retriever and test doubles."""

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return ranked chunk results for one query."""
        ...


_RETRIEVER: Retriever | None = None
_RETRIEVER_LOCK = threading.RLock()


def configure_retriever(retriever: Retriever | None) -> None:
    """Set or clear the process-wide retriever used by the graph node."""
    global _RETRIEVER
    with _RETRIEVER_LOCK:
        _RETRIEVER = retriever
        if retriever is not None:
            LOGGER.info("Configured retriever: %s", type(retriever).__name__)


def _get_retriever() -> Retriever:
    with _RETRIEVER_LOCK:
        if _RETRIEVER is None:
            raise RuntimeError(
                "No retriever is configured. Call configure_retriever() once "
                "when building the application graph."
            )
        return _RETRIEVER


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _as_query_list(value: Any) -> list[str]:
    if isinstance(value, str):
        values: Sequence[Any] = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = value
    else:
        return []

    queries: list[str] = []
    seen: set[str] = set()
    for item in values:
        if isinstance(item, Mapping):
            item = item.get("query") or item.get("sub_query") or item.get("question")
        if not isinstance(item, str):
            continue
        query = " ".join(item.split())
        key = query.casefold()
        if query and key not in seen:
            seen.add(key)
            queries.append(query)
    return queries


def _original_query(state: Mapping[str, Any]) -> str:
    for key in ("query", "user_query", "question"):
        value = state.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def _verifier_queries(state: Mapping[str, Any]) -> list[str]:
    for key in ("missing_evidence_queries", "missing_claims", "verifier_feedback"):
        queries = _as_query_list(state.get(key))
        if queries:
            return queries
    return []


def _chunk_identity(passage: Mapping[str, Any]) -> str:
    arxiv_id = str(passage["arxiv_id"])
    chunk_id = passage.get("chunk_id")
    if isinstance(chunk_id, str) and chunk_id.strip():
        return f"{arxiv_id}::{chunk_id}"

    content = f"{arxiv_id}\0{passage['text']}".encode()
    digest = hashlib.sha256(content).hexdigest()
    return f"{arxiv_id}::sha256:{digest}"


def _validate_result(
    result: Any, query: str
) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise TypeError("retriever result must be a mapping")
    arxiv_id = result.get("arxiv_id")
    text = result.get("text")
    score = result.get("score")
    rank = result.get("rank")
    source = result.get("source")
    if not isinstance(arxiv_id, str) or not arxiv_id.strip():
        raise ValueError("retriever result is missing a non-empty arxiv_id")
    if not isinstance(text, str):
        raise TypeError("retriever result text must be a string")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("retriever result score must be numeric")
    if not math.isfinite(float(score)):
        raise ValueError("retriever result score must be finite")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("retriever result rank must be a positive integer")
    if not isinstance(source, str) or not source:
        raise ValueError("retriever result is missing a source")

    passage = dict(result)
    passage["score"] = float(score)
    passage["matched_sub_query"] = query
    passage["chunk_identity"] = _chunk_identity(passage)
    if "page" not in passage and passage.get("page_start") is not None:
        passage["page"] = passage["page_start"]
    return passage


def _score(passage: Mapping[str, Any]) -> float:
    value = passage.get("score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float("-inf")
    parsed = float(value)
    return parsed if math.isfinite(parsed) else float("-inf")


def _merge_passages(
    previous: Sequence[Any], fresh: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    merged: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    duplicate_count = 0

    for old in previous:
        if not isinstance(old, Mapping):
            LOGGER.warning("Ignoring malformed item in existing passages")
            continue
        if not isinstance(old.get("arxiv_id"), str) or not isinstance(
            old.get("text"), str
        ):
            LOGGER.warning("Ignoring existing passage without arxiv_id and text")
            continue

        passage = dict(old)
        identity = str(passage.get("chunk_identity") or _chunk_identity(passage))
        passage["chunk_identity"] = identity
        if identity in positions:
            duplicate_count += 1
            existing_index = positions[identity]
            existing = merged[existing_index]
            if _score(passage) > _score(existing):
                citation_id = existing.get("citation_id")
                citation_number = existing.get("citation_number")
                passage["citation_id"] = citation_id
                passage["citation_number"] = citation_number
                merged[existing_index] = passage
            continue

        citation_number = len(merged) + 1
        passage.setdefault("citation_number", citation_number)
        passage.setdefault("citation_id", f"[{citation_number}]")
        positions[identity] = len(merged)
        merged.append(passage)

    for passage in fresh:
        identity = str(passage["chunk_identity"])
        if identity in positions:
            duplicate_count += 1
            existing_index = positions[identity]
            existing = merged[existing_index]
            if _score(passage) > _score(existing):
                replacement = dict(passage)
                replacement["citation_number"] = existing["citation_number"]
                replacement["citation_id"] = existing["citation_id"]
                merged[existing_index] = replacement
            continue

        citation_number = len(merged) + 1
        new_passage = dict(passage)
        new_passage["citation_number"] = citation_number
        new_passage["citation_id"] = f"[{citation_number}]"
        positions[identity] = len(merged)
        merged.append(new_passage)

    return merged, duplicate_count


def _is_sufficient(passages: Sequence[Mapping[str, Any]]) -> bool:
    qualifying = sum(
        _score(passage) >= MIN_EVIDENCE_SCORE for passage in passages
    )
    return qualifying >= MIN_EVIDENCE_PASSAGES


def retriever_node(state: Mapping[str, Any]) -> dict[str, Any]:
    """Retrieve evidence and return only fields updated by this node.

    LangGraph supplies the current state as a mapping and merges this partial
    dictionary into that state. Configure the retriever once at application
    startup; repeated graph calls reuse that same object.
    """
    max_rounds = _positive_int(
        state.get("max_rounds"), MAX_RETRIEVAL_ROUNDS
    )
    existing_round = _positive_int(state.get("retrieval_round"), 1)
    previous = state.get("passages", [])
    if not isinstance(previous, Sequence) or isinstance(previous, (str, bytes)):
        previous = []

    retrieval_log_value = state.get("retrieval_log", [])
    retrieval_log = (
        list(retrieval_log_value)
        if isinstance(retrieval_log_value, Sequence)
        and not isinstance(retrieval_log_value, (str, bytes))
        else []
    )

    if state.get("retrieval_stop") is True:
        return {"retrieval_stop": True}

    verifier_queries = _verifier_queries(state)
    is_follow_up = bool(verifier_queries)
    if existing_round > max_rounds or (
        is_follow_up and existing_round >= max_rounds
    ):
        stop_entry = {
            "round": existing_round,
            "stopped": True,
            "reason": "max_rounds_reached",
            "queries": [],
            "retrieval_seconds": 0.0,
        }
        retrieval_log.append(stop_entry)
        previous_passages = [
            dict(item) for item in previous if isinstance(item, Mapping)
        ]
        return {
            "retrieval_round": existing_round,
            "max_rounds": max_rounds,
            "passages": previous_passages,
            "evidence_sufficient": _is_sufficient(previous_passages),
            "retrieval_log": retrieval_log,
            "retrieval_stop": True,
            "retrieval_error": None,
        }

    retrieval_round = existing_round + 1 if is_follow_up else existing_round
    if is_follow_up:
        queries = verifier_queries
    else:
        queries = _as_query_list(state.get("sub_queries"))
        if not queries:
            fallback = _original_query(state)
            queries = [fallback] if fallback else []

    for query in queries:
        if len(query) < _MIN_QUERY_LENGTH:
            LOGGER.warning("Retrieving with very short query: %r", query)

    retrieval_started = time.perf_counter()
    query_logs: list[dict[str, Any]] = []
    fresh_by_identity: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    raw_result_count = 0
    invalid_result_count = 0
    excluded_count = 0
    candidate_k = CANDIDATES_K * retrieval_round

    retriever: Retriever | None = None
    if not queries:
        errors.append("No retrieval query is available in the state")
    else:
        state_retriever = state.get("retriever")
        if state_retriever is not None:
            if callable(getattr(state_retriever, "retrieve", None)):
                retriever = state_retriever
            else:
                errors.append("State retriever must implement retrieve(query, k)")
        else:
            try:
                retriever = _get_retriever()
            except RuntimeError as exc:
                LOGGER.error("%s", exc)
                errors.append(str(exc))

    existing_identities = {
        str(item.get("chunk_identity") or _chunk_identity(item))
        for item in previous
        if isinstance(item, Mapping)
        and isinstance(item.get("arxiv_id"), str)
        and isinstance(item.get("text"), str)
    }

    if retriever is not None:
        for query in queries:
            query_started = time.perf_counter()
            try:
                results = retriever.retrieve(query, candidate_k)
                if not isinstance(results, Sequence) or isinstance(
                    results, (str, bytes)
                ):
                    raise TypeError("retrieve() must return a sequence of results")
                raw_result_count += len(results)
                accepted = 0
                for result in results:
                    try:
                        passage = _validate_result(result, query)
                    except (TypeError, ValueError) as exc:
                        invalid_result_count += 1
                        errors.append(f"{query!r}: invalid result: {exc}")
                        continue

                    identity = passage["chunk_identity"]
                    if identity in existing_identities:
                        excluded_count += 1
                        continue
                    current = fresh_by_identity.get(identity)
                    if current is None or _score(passage) > _score(current):
                        fresh_by_identity[identity] = passage
                    accepted += 1
                query_logs.append(
                    {
                        "query": query,
                        "result_count": len(results),
                        "accepted_count": accepted,
                        "seconds": time.perf_counter() - query_started,
                    }
                )
            except Exception as exc:
                error = f"{query!r}: {type(exc).__name__}: {exc}"
                LOGGER.exception("Retriever failed for sub-query %r", query)
                errors.append(error)
                query_logs.append(
                    {
                        "query": query,
                        "result_count": 0,
                        "accepted_count": 0,
                        "seconds": time.perf_counter() - query_started,
                        "error": error,
                    }
                )

    fresh_passages = sorted(
        fresh_by_identity.values(),
        key=lambda passage: -_score(passage),
    )[: _positive_int(state.get("top_k"), FINAL_K)]
    merge_started = time.perf_counter()
    passages, duplicate_count = _merge_passages(previous, fresh_passages)
    merge_seconds = time.perf_counter() - merge_started
    retrieval_seconds = time.perf_counter() - retrieval_started

    log_entry = {
        "round": retrieval_round,
        "queries": queries,
        "candidate_k": candidate_k,
        "query_log": query_logs,
        "raw_result_count": raw_result_count,
        "invalid_result_count": invalid_result_count,
        "excluded_existing_count": excluded_count,
        "duplicate_count": duplicate_count,
        "new_passage_count": len(fresh_passages),
        "passage_count": len(passages),
        "retrieval_seconds": retrieval_seconds,
        "merge_seconds": merge_seconds,
        "stopped": retrieval_round >= max_rounds,
    }
    retrieval_log.append(log_entry)

    return {
        "retrieval_round": retrieval_round,
        "max_rounds": max_rounds,
        "passages": passages,
        "evidence_sufficient": _is_sufficient(passages),
        "retrieval_log": retrieval_log,
        "retrieval_stop": retrieval_round >= max_rounds,
        "retrieval_error": "; ".join(errors) if errors else None,
    }
