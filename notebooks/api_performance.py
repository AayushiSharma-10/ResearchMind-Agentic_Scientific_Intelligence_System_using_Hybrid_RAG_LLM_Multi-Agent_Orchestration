# Part 4 | Owner: Member 2 | Module: API performance evaluation
"""Measure local API latency and compare retrieval modes on labeled questions."""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

LOGGER = logging.getLogger(__name__)
DEFAULT_QUERIES_PATH = Path("data/evaluation/queries.json")
DEFAULT_MODES = ("bm25", "dense", "hybrid")


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def evaluate_api(
    base_url: str,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    modes: tuple[str, ...] = DEFAULT_MODES,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """POST every labeled question for each selected retrieval mode."""
    if not queries_path.is_file():
        raise FileNotFoundError(f"Evaluation queries not found: {queries_path}")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"No evaluation queries found in {queries_path}")

    records: list[dict[str, Any]] = []
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=120.0) as client:
        for mode in modes:
            for query in queries:
                question = query.get("question")
                if not isinstance(question, str) or not question.strip():
                    LOGGER.warning(
                        "Skipping query %r with no question text", query.get("id")
                    )
                    continue
                started = time.perf_counter()
                try:
                    response = client.post(
                        "/query",
                        json={
                            "question": question,
                            "top_k": top_k,
                            "mode": mode,
                        },
                    )
                    response.raise_for_status()
                    payload = response.json()
                except httpx.HTTPError as exc:
                    elapsed = time.perf_counter() - started
                    LOGGER.error(
                        "API request failed for query %s / %s after %.3fs: %s",
                        query.get("id"),
                        mode,
                        elapsed,
                        exc,
                    )
                    records.append(
                        {
                            "query_id": query.get("id"),
                            "question": question,
                            "mode": mode,
                            "latency": elapsed,
                            "error": str(exc),
                        }
                    )
                    continue

                elapsed = time.perf_counter() - started
                timings = payload.get("timings", {})
                records.append(
                    {
                        "query_id": query.get("id"),
                        "question": question,
                        "mode": mode,
                        "latency": elapsed,
                        "stage_timings": timings,
                        "answer": payload.get("answer"),
                        "evidence_count": len(payload.get("evidence", [])),
                    }
                )
    return records


def report(records: list[dict[str, Any]]) -> None:
    """Print latency summaries by mode and the slowest successful requests."""
    modes = sorted({str(record["mode"]) for record in records})
    for mode in modes:
        failed_count = sum(
            record["mode"] == mode and "error" in record for record in records
        )
        successful = [
            record
            for record in records
            if record["mode"] == mode and "error" not in record
        ]
        latencies = [float(record["latency"]) for record in successful]
        print(
            f"{mode}: requests={len(successful)}, "
            f"failed={failed_count}, "
            f"mean={statistics.mean(latencies) if latencies else 0.0:.3f}s, "
            f"median={statistics.median(latencies) if latencies else 0.0:.3f}s, "
            f"p95={_percentile(latencies, 0.95):.3f}s"
        )
        if successful:
            stage_names = (
                "planning",
                "retrieval",
                "rerank",
                "synthesis",
                "verification",
            )
            stage_means = {
                name: statistics.mean(
                    float(record.get("stage_timings", {}).get(name, 0.0))
                    for record in successful
                )
                for name in stage_names
            }
            print(f"  mean stage timings: {stage_means}")

    slowest = sorted(
        (record for record in records if "error" not in record),
        key=lambda record: float(record["latency"]),
        reverse=True,
    )[:5]
    print("\nSlowest successful requests:")
    for record in slowest:
        print(
            f"- {record['latency']:.3f}s [{record['mode']}] "
            f"{record['query_id']}: {record['question']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=DEFAULT_MODES,
        default=list(DEFAULT_MODES),
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    report(
        evaluate_api(
            args.base_url,
            args.queries,
            tuple(args.modes),
            args.top_k,
        )
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
