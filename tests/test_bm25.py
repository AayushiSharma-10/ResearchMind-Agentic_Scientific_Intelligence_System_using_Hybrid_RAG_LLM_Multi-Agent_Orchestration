"""Tests for ResearchMind's BM25 sparse retrieval module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchmind.retrieval.bm25 import BM25Retriever, load_chunks, tokenize

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def chunks() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "paper-a::chunk-0000",
            "paper_id": "paper-a",
            "title": "Sparse retrieval",
            "text": "BM25 scores exact lexical matches for scientific search.",
        },
        {
            "chunk_id": "paper-b::chunk-0000",
            "paper_id": "paper-b",
            "title": "Dense retrieval",
            "text": "FAISS indexes dense vector embeddings for semantic search.",
        },
        {
            "chunk_id": "paper-c::chunk-0000",
            "paper_id": "paper-c",
            "title": "Hybrid retrieval",
            "text": "Reciprocal rank fusion combines ranked results.",
        },
        {
            "chunk_id": "paper-d::chunk-0000",
            "paper_id": "paper-d",
            "title": "Reranking",
            "text": "A cross encoder reranks retrieved passages.",
        },
        {
            "chunk_id": "paper-e::chunk-0000",
            "paper_id": "paper-e",
            "title": "Technical terms",
            "text": "GPT-4 and self-RAG can be evaluated with ColBERTv2.",
        },
        {
            "chunk_id": "paper-f::chunk-0000",
            "paper_id": "paper-f",
            "title": "BM25",
            "text": "BM25 BM25Okapi applies term frequency and document length normalization.",
        },
    ]


def test_tokenizer_preserves_technical_terms_and_removes_stopwords() -> None:
    assert tokenize("The BM25, GPT-4, self-RAG, and ColBERTv2 methods") == [
        "bm25",
        "gpt-4",
        "self-rag",
        "colbertv2",
        "methods",
    ]


def test_exact_term_query_ranks_matching_chunk_first(chunks: list[dict[str, object]]) -> None:
    retriever = BM25Retriever()
    retriever.build(chunks)

    results = retriever.search("BM25Okapi", k=3)

    assert results[0]["chunk_id"] == "paper-f::chunk-0000"
    assert results[0]["rank"] == 1
    assert results[0]["source"] == "bm25"


def test_search_results_preserve_citation_metadata() -> None:
    chunk = {
        "chunk_id": "arxiv-123::chunk-0000",
        "arxiv_id": "arxiv-123",
        "title": "A study of retrieval",
        "authors": ["A. Author"],
        "published": "2026-01-01",
        "categories": ["cs.IR"],
        "chunk_index": 0,
        "doi": "10.1234/example",
        "abs_url": "https://example.org/paper",
        "pdf_url": "https://example.org/paper.pdf",
        "text": "This paper studies retrieval methods.",
    }

    retriever = BM25Retriever()
    retriever.build(
        [
            chunk,
            {
                "chunk_id": "arxiv-456::chunk-0000",
                "arxiv_id": "arxiv-456",
                "text": "Semantic embeddings support meaning-based search.",
            },
            {
                "chunk_id": "arxiv-789::chunk-0000",
                "arxiv_id": "arxiv-789",
                "text": "Ranking algorithms order relevant documents.",
            },
        ]
    )

    result = retriever.search("retrieval", k=1)[0]

    assert result["chunk_id"] == chunk["chunk_id"]
    assert result["paper_id"] == chunk["arxiv_id"]
    assert result["authors"] == chunk["authors"]
    assert result["published"] == chunk["published"]
    assert result["categories"] == chunk["categories"]
    assert result["chunk_index"] == chunk["chunk_index"]
    assert result["doi"] == chunk["doi"]
    assert result["abs_url"] == chunk["abs_url"]
    assert result["pdf_url"] == chunk["pdf_url"]
    assert result["rank"] == 1
    assert result["source"] == "bm25"


def test_save_load_round_trip(
    chunks: list[dict[str, object]], tmp_path: Path
) -> None:
    retriever = BM25Retriever(k1=1.2, b=0.6)
    retriever.build(chunks)
    expected = retriever.search("BM25", k=3)
    index_path = tmp_path / "indexes" / "bm25.pkl"
    retriever.save(index_path)

    loaded = BM25Retriever().load(index_path)

    assert loaded.k1 == 1.2
    assert loaded.b == 0.6
    assert loaded.search("BM25", k=3) == expected


def test_load_chunks_normalizes_a_sample_of_real_processed_output(tmp_path: Path) -> None:
    actual_chunks = _PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    if not actual_chunks.is_file():
        pytest.skip("Repository's processed chunks.jsonl is not available")
    with actual_chunks.open(encoding="utf-8") as stream:
        sample = [json.loads(next(stream)) for _ in range(2)]

    sample_dir = tmp_path / "processed"
    sample_dir.mkdir()
    (sample_dir / "chunks.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in sample),
        encoding="utf-8",
    )
    (sample_dir / "papers.jsonl").write_text(
        json.dumps(
            {"arxiv_id": "whole-paper", "title": "Must not index", "text": "paper text"}
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_chunks(sample_dir)

    assert len(loaded) == 2
    assert loaded[0]["chunk_id"] == sample[0]["chunk_id"]
    assert loaded[0]["paper_id"] == sample[0]["arxiv_id"]
    assert loaded[0]["title"] == sample[0]["title"]
    assert loaded[0]["page"] is None
    assert loaded[0]["section"] is None
    assert loaded[0]["text"] == sample[0]["text"]


def test_search_edge_cases(chunks: list[dict[str, object]]) -> None:
    retriever = BM25Retriever()
    retriever.build(chunks)

    assert retriever.search("", k=5) == []
    assert retriever.search("the and of", k=5) == []
    assert retriever.search("BM25", k=0) == []
    oversized_k_results = retriever.search("BM25", k=100)
    assert len(oversized_k_results) == 2
    assert [result["rank"] for result in oversized_k_results] == [1, 2]
    assert retriever.search("no-such-term", k=5) == []


def test_empty_corpus_and_garbled_text_are_safe() -> None:
    empty = BM25Retriever()
    empty.build([])
    assert empty.search("research") == []

    garbled = BM25Retriever()
    garbled.build(
        [
            {"chunk_id": "empty", "paper_id": "p1", "text": ""},
            {"chunk_id": "symbols", "paper_id": "p2", "text": "☃️ !!!"},
        ]
    )
    assert garbled.search("research") == []


def test_empty_processed_directory_is_safe(tmp_path: Path) -> None:
    assert load_chunks(tmp_path / "missing") == []
