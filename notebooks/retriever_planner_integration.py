"""Exercise the Planner-to-Retriever contract without loading models."""

from __future__ import annotations

import logging
from typing import Any

from researchmind.agents.retriever_agent import (
    configure_retriever,
    retriever_node,
)

LOGGER = logging.getLogger(__name__)


class DemoRetriever:
    """Local fixture retriever for the hand-off demo."""

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        rows = [
            {
                "chunk_id": "demo-paper::chunk-0000",
                "arxiv_id": "demo-paper",
                "title": "Retrieval demo",
                "text": f"Demo evidence relevant to: {query}",
                "page_start": 1,
                "section": "Introduction",
                "score": 0.91,
                "rank": 1,
                "source": "faiss",
            },
            {
                "chunk_id": "second-paper::chunk-0000",
                "arxiv_id": "second-paper",
                "title": "Second retrieval demo",
                "text": f"Additional context for: {query}",
                "score": 0.72,
                "rank": 2,
                "source": "bm25",
            },
        ]
        return rows[:k]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    configure_retriever(DemoRetriever())

    # This mirrors the proposed Planner output until planner_agent.py is ready.
    planner_output = {
        "query": "How do dense and lexical retrieval complement each other?",
        "sub_queries": [
            "dense retrieval semantic matching",
            "lexical retrieval exact terms",
        ],
    }
    update = retriever_node(planner_output)

    print("Planner sub-queries:")
    for query in planner_output["sub_queries"]:
        print(f"- {query}")
    print("\nRetrieved passages:")
    for passage in update["passages"]:
        print(
            f"{passage['citation_id']} {passage['arxiv_id']} "
            f"score={passage['score']:.3f} source={passage['source']} "
            f"matched={passage['matched_sub_query']!r}"
        )
        print(f"  {passage['text']}")
    for query_log in update["retrieval_log"][-1]["query_log"]:
        print(f"Timing: {query_log['query']!r} {query_log['seconds']:.6f}s")
    print(
        f"Total retrieval: "
        f"{update['retrieval_log'][-1]['retrieval_seconds']:.6f}s"
    )
    print(f"Evidence sufficient: {update['evidence_sufficient']}")


if __name__ == "__main__":
    main()
