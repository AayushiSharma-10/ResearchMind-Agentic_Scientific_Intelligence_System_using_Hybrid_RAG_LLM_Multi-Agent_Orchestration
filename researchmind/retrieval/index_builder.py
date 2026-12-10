"""Build persistent sparse and dense indexes for the processed paper corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from researchmind.config import BM25_INDEX_PATH, FAISS_INDEX_PATH, PROCESSED_DATA_DIR
from researchmind.retrieval.bm25 import BM25Retriever, load_chunks
from researchmind.retrieval.faiss_store import FaissRetriever


def build_corpus_indexes(
    processed_dir: str | Path = PROCESSED_DATA_DIR,
    bm25_index_path: str | Path = BM25_INDEX_PATH,
    faiss_index_path: str | Path = FAISS_INDEX_PATH,
    embedder: Any | None = None,
) -> tuple[int, Path, Path]:
    """Build and save BM25 and FAISS indexes from processed chunk JSONL files."""
    chunks = load_chunks(processed_dir)
    if not chunks:
        raise ValueError(
            f"No valid chunks found in {processed_dir}; process papers before indexing."
        )

    bm25 = BM25Retriever(index_path=bm25_index_path)
    bm25.build(chunks)

    faiss_chunks = [{**chunk, "arxiv_id": chunk["paper_id"]} for chunk in chunks]
    dense = FaissRetriever(index_path=faiss_index_path, embedder=embedder)
    dense.build(faiss_chunks)

    bm25_path = bm25.save()
    faiss_path = dense.save()
    return len(chunks), bm25_path, faiss_path
