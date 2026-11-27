"""Tests for dense embedding and FAISS retrieval."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from researchmind.retrieval.embeddings import Embedder, _normalize_vectors
from researchmind.retrieval.faiss_store import FaissRetriever


@pytest.fixture
def chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "paper-a::chunk-0",
            "arxiv_id": "paper-a",
            "title": "Feline rest",
            "text": "feline resting on a rug",
        },
        {"chunk_id": "paper-b::chunk-0", "arxiv_id": "paper-b", "text": "neural networks classify images"},
        {"chunk_id": "paper-a::chunk-1", "arxiv_id": "paper-a", "text": "a cat is sleeping on the carpet"},
        {"chunk_id": "paper-c::chunk-0", "arxiv_id": "paper-c", "text": "sparse keyword retrieval with BM25"},
        {"chunk_id": "paper-d::chunk-0", "arxiv_id": "paper-d", "text": "dense semantic vector search"},
        {"chunk_id": "paper-e::chunk-0", "arxiv_id": "paper-e", "text": "cross encoder relevance ranking"},
        {"chunk_id": "paper-f::chunk-0", "arxiv_id": "paper-f", "text": "FAISS nearest-neighbor indexing"},
        {"chunk_id": "paper-g::chunk-0", "arxiv_id": "paper-g", "text": "scientific document retrieval"},
        {"chunk_id": "paper-h::chunk-0", "arxiv_id": "paper-h", "text": "transformer language models"},
    ]


class FakeEmbedder:
    """Small deterministic encoder for index behavior tests."""

    def __init__(self) -> None:
        self.vectors = {
            "feline resting on a rug": [1.0, 0.0, 0.0],
            "neural networks classify images": [0.0, 1.0, 0.0],
            "a cat is sleeping on the carpet": [0.9, 0.1, 0.0],
            "sparse keyword retrieval with BM25": [0.0, 0.0, 1.0],
            "dense semantic vector search": [0.0, 0.7, 0.7],
            "cross encoder relevance ranking": [0.3, 0.7, 0.0],
            "FAISS nearest-neighbor indexing": [0.0, 0.2, 0.8],
            "scientific document retrieval": [0.2, 0.1, 0.7],
            "transformer language models": [0.0, 0.9, 0.1],
        }

    def embed_documents(
        self, texts: Sequence[str], **_: Any
    ) -> np.ndarray:
        return _normalize_vectors(
            np.asarray([self.vectors[text] for text in texts], dtype=np.float32)
        )

    def embed_query(self, query: str) -> np.ndarray:
        vector = (
            [1.0, 0.0, 0.0]
            if "feline" in query.casefold() or "cat" in query.casefold()
            else [0.0, 0.0, 0.0]
        )
        return _normalize_vectors(np.asarray(vector, dtype=np.float32))[0]


def _requires_faiss() -> None:
    if importlib.util.find_spec("faiss") is None:
        pytest.skip("Install faiss-cpu to run FAISS index tests")
    try:
        importlib.import_module("faiss")
    except ImportError as exc:
        pytest.skip(f"FAISS native library is unavailable in this environment: {exc}")


def test_embedding_shape_and_l2_normalization() -> None:
    vectors = _normalize_vectors(np.asarray([[3.0, 4.0], [0.0, 2.0]]))
    assert vectors.shape == (2, 2)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embedding_cache_tracks_text_and_row_order(tmp_path: Path) -> None:
    class CountingModel:
        model_name = "test-model"

        def __init__(self) -> None:
            self.calls = 0

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: Sequence[str], **_: Any) -> np.ndarray:
            self.calls += 1
            return np.asarray(
                [[float(len(text)), 1.0] for text in texts], dtype=np.float32
            )

    model = CountingModel()
    embedder = Embedder(model=model, cache_path=tmp_path / "vectors.npz", device="cpu")
    initial = embedder.embed_documents(["alpha", "beta"], show_progress=False)
    embedder.embed_documents(["alpha", "beta"], show_progress=False)
    assert model.calls == 1
    changed = embedder.embed_documents(["beta", "alpha"], show_progress=False)
    assert model.calls == 2
    assert not np.array_equal(initial, changed)
    embedder.embed_documents(["alpha"], show_progress=False)
    assert model.calls == 3


def test_bge_query_prefix_is_not_added_to_documents(tmp_path: Path) -> None:
    class RecordingModel:
        def __init__(self) -> None:
            self.inputs: list[str] = []

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: Sequence[str], **_: Any) -> np.ndarray:
            self.inputs.extend(texts)
            return np.asarray([[1.0, 1.0] for _ in texts], dtype=np.float32)

    model = RecordingModel()
    embedder = Embedder(
        model_name="BAAI/bge-small-en-v1.5",
        model=model,
        cache_path=tmp_path / "vectors.npz",
        device="cpu",
    )
    embedder.embed_documents(["a document"], show_progress=False)
    embedder.embed_query("a question")
    assert model.inputs == [
        "a document",
        "Represent this sentence for searching relevant passages: a question",
    ]


@pytest.mark.parametrize("query", ["feline napping", ""])
def test_search_results_preserve_format_and_empty_query(
    chunks: list[dict[str, Any]], query: str
) -> None:
    _requires_faiss()
    retriever = FaissRetriever(embedder=FakeEmbedder())
    retriever.build(chunks)
    results = retriever.search(query, k=100)
    if not query:
        assert results == []
        return
    assert results[0]["arxiv_id"] == "paper-a"
    assert results[0]["text"] == chunks[0]["text"]
    assert results[0]["chunk_id"] == chunks[0]["chunk_id"]
    assert set(chunks[0]) <= results[0].keys()
    assert results[0]["rank"] == 1
    assert results[0]["source"] == "faiss"
    assert isinstance(results[0]["score"], float)
    assert len(results) == len(chunks)


def test_result_metadata_matches_bm25_standard_fields(
    chunks: list[dict[str, Any]]
) -> None:
    _requires_faiss()
    from researchmind.retrieval.bm25 import BM25Retriever

    dense = FaissRetriever(embedder=FakeEmbedder())
    dense.build(chunks)
    sparse = BM25Retriever()
    sparse.build(chunks)
    dense_result = dense.search("feline", k=1)[0]
    sparse_result = sparse.search("feline", k=1)[0]
    standard_fields = {"score", "rank", "source", "text", "chunk_id"}
    assert standard_fields <= dense_result.keys()
    assert standard_fields <= sparse_result.keys()
    assert dense_result["source"] == "faiss"
    assert sparse_result["source"] == "bm25"
    assert dense_result["arxiv_id"] == chunks[0]["arxiv_id"]


def test_save_load_round_trip_and_count_mismatch(
    chunks: list[dict[str, Any]], tmp_path: Path
) -> None:
    _requires_faiss()
    retriever = FaissRetriever(embedder=FakeEmbedder())
    retriever.build(chunks)
    expected = retriever.search("feline", k=4)
    index_path = tmp_path / "faiss.npz"
    retriever.save(index_path)

    loaded = FaissRetriever(embedder=FakeEmbedder()).load(index_path)
    assert loaded.search("feline", k=4) == expected

    with np.load(index_path, allow_pickle=False) as saved:
        payload = {key: np.asarray(saved[key]) for key in saved.files}
    payload["chunk_count"] = np.asarray(len(chunks) + 1)
    broken_path = tmp_path / "mismatched.npz"
    with broken_path.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    with pytest.raises(ValueError, match="chunk count"):
        FaissRetriever().load(broken_path)


def test_search_papers_deduplicates_and_empty_corpus(
    chunks: list[dict[str, Any]]
) -> None:
    _requires_faiss()
    retriever = FaissRetriever(embedder=FakeEmbedder())
    retriever.build(chunks)
    papers = retriever.search_papers("feline", k=20)
    paper_ids = [result["arxiv_id"] for result in papers]
    assert paper_ids[:2] == ["paper-a", "paper-b"]
    assert len(paper_ids) == len(set(paper_ids))
    assert [row["rank"] for row in papers] == list(range(1, len(papers) + 1))

    retriever.build([chunks[-1]])
    assert [row["chunk_id"] for row in retriever.search("feline", k=10)] == [
        chunks[-1]["chunk_id"]
    ]

    empty = FaissRetriever(embedder=FakeEmbedder())
    empty.build([])
    assert empty.search("feline") == []
    assert empty.search_papers("feline") == []


# Keep model-download tests opt-in so the default suite works offline.
@pytest.mark.skipif(
    os.environ.get("RESEARCHMIND_RUN_MODEL_TESTS") != "1",
    reason="Set RESEARCHMIND_RUN_MODEL_TESTS=1 to download/load the embedding model",
)
def test_downloaded_embedding_model_retrieves_paraphrase(
    chunks: list[dict[str, Any]], tmp_path: Path
) -> None:
    _requires_faiss()
    retriever = FaissRetriever(
        embedder=Embedder(cache_path=tmp_path / "model-cache.npz")
    )
    retriever.build(chunks)
    assert retriever.search("a feline is taking a nap on carpet", k=1)[0]["arxiv_id"] == "paper-a"
