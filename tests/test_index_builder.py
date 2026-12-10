"""Tests for building the persistent corpus retrieval indexes."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from researchmind.retrieval.bm25 import BM25Retriever
from researchmind.retrieval.faiss_store import FaissRetriever
from researchmind.retrieval.index_builder import build_corpus_indexes


class FakeEmbedder:
    def embed_documents(self, texts: Sequence[str], **_: Any) -> np.ndarray:
        return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


def _write_chunks(processed_dir: Path) -> None:
    processed_dir.mkdir()
    records = [
        {
            "chunk_id": "paper-a::chunk-0000",
            "arxiv_id": "paper-a",
            "title": "Hybrid retrieval",
            "chunk_index": 0,
            "text": "BM25 and dense retrieval find relevant research passages.",
        },
        {
            "chunk_id": "paper-b::chunk-0000",
            "arxiv_id": "paper-b",
            "title": "Scientific search",
            "chunk_index": 0,
            "text": "Research papers are indexed for semantic search.",
        },
        {
            "chunk_id": "paper-c::chunk-0000",
            "arxiv_id": "paper-c",
            "title": "Research evidence",
            "chunk_index": 0,
            "text": "Evidence grounding improves research answers.",
        },
    ]
    path = processed_dir / "chunks.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_build_corpus_indexes_persists_bm25_and_faiss(
    tmp_path: Path,
) -> None:
    pytest.importorskip("faiss")
    processed_dir = tmp_path / "processed"
    _write_chunks(processed_dir)
    bm25_path = tmp_path / "indexes" / "bm25.pkl"
    faiss_path = tmp_path / "indexes" / "faiss_store.npz"

    count, saved_bm25_path, saved_faiss_path = build_corpus_indexes(
        processed_dir,
        bm25_path,
        faiss_path,
        embedder=FakeEmbedder(),
    )

    assert count == 3
    assert saved_bm25_path == bm25_path
    assert saved_faiss_path == faiss_path
    assert (
        BM25Retriever(index_path=bm25_path).load().search("BM25", k=1)[0]["paper_id"] == "paper-a"
    )
    dense = FaissRetriever(index_path=faiss_path, embedder=FakeEmbedder()).load()
    assert {row["arxiv_id"] for row in dense.search("research", k=3)} == {
        "paper-a",
        "paper-b",
        "paper-c",
    }


def test_build_corpus_indexes_rejects_empty_corpus(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    bm25_path = tmp_path / "indexes" / "bm25.pkl"
    faiss_path = tmp_path / "indexes" / "faiss_store.npz"

    with pytest.raises(ValueError, match="No valid chunks"):
        build_corpus_indexes(processed_dir, bm25_path, faiss_path, FakeEmbedder())

    assert not bm25_path.exists()
    assert not faiss_path.exists()


def test_index_cli_reports_saved_index_paths(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from researchmind import cli

    monkeypatch.setattr(
        sys,
        "argv",
        ["researchmind", "index"],
    )
    monkeypatch.setattr(
        cli,
        "build_corpus_indexes",
        lambda: (12, Path("data/indexes/bm25.pkl"), Path("data/indexes/faiss_store.npz")),
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Indexed 12 corpus chunks." in output
    assert (
        "BM25 index: data\\indexes\\bm25.pkl" in output
        or "BM25 index: data/indexes/bm25.pkl" in output
    )
    assert (
        "FAISS index: data\\indexes\\faiss_store.npz" in output
        or "FAISS index: data/indexes/faiss_store.npz" in output
    )
