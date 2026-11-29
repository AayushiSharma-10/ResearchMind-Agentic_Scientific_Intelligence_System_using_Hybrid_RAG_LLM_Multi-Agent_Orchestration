"""Run Member 1 hybrid evaluation with the team's BM25 and FAISS retrievers.

Example (from repository root, after Member 2 dependencies are installed):
python -m member1_work.hybrid_eval --data data --embedding-model BAAI/bge-small-en-v1.5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .member1_retrieval_evaluation import evaluate_hybrid


def run(
    data_root: str | Path,
    *,
    embedding_model: str,
    k: int = 10,
    candidate_k: int = 50,
    rrf_k: int = 60,
) -> dict:
    """Build the real shared indexes in memory and evaluate fused results."""
    # Imports are delayed so baseline evaluation does not require optional dense dependencies.
    try:
        from researchmind.retrieval.bm25 import BM25Retriever, load_chunks
        from researchmind.retrieval.embeddings import Embedder
        from researchmind.retrieval.faiss_store import FaissRetriever
        from researchmind.io_utils import read_jsonl
    except ImportError as exc:
        raise RuntimeError(
            "The team hybrid modules/dependencies are unavailable. Run this from "
            "the complete team repository with Member 2's retrieval dependencies installed."
        ) from exc

    root = Path(data_root)
    chunk_path = root / "processed" / "chunks.jsonl"
    if not chunk_path.is_file():
        raise FileNotFoundError(f"Processed chunks not found: {chunk_path}")
    sparse_chunks = load_chunks(root / "processed")
    dense_chunks = read_jsonl(chunk_path)
    if not sparse_chunks or not dense_chunks:
        raise ValueError("The processed chunk file is empty or has no valid records")

    sparse = BM25Retriever()
    sparse.build(sparse_chunks)
    embedder = Embedder(model_name=embedding_model)
    dense = FaissRetriever(embedder=embedder)
    dense.build(dense_chunks)
    return evaluate_hybrid(
        root,
        sparse,
        dense,
        k=k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", help="Project data directory")
    parser.add_argument("--embedding-model", required=True,
                        help="Sentence-transformers model name used by Member 2")
    parser.add_argument("-k", "--k", type=int, default=10, help="Evaluation cutoff")
    parser.add_argument("--candidate-k", type=int, default=50,
                        help="Candidates fetched from each retriever before fusion")
    parser.add_argument("--rrf-k", type=int, default=60,
                        help="RRF rank constant")
    args = parser.parse_args()
    report = run(
        args.data,
        embedding_model=args.embedding_model,
        k=args.k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
    )
    print(f"Hybrid metrics: {report['metrics']}")
    print(f"Report: {report['output_path']}")


if __name__ == "__main__":
    main()
