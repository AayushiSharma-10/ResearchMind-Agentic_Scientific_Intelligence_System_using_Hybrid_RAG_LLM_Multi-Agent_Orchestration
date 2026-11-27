# Part 2 | Owner: Member 2 | Module: FAISS dense retrieval
"""Exact cosine-similarity search over normalized sentence embeddings."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from researchmind.retrieval.embeddings import Embedder

LOGGER = logging.getLogger(__name__)
DEFAULT_INDEX_PATH = Path("data/indexes/faiss_store.npz")
_FORMAT_VERSION = 1


def _load_faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise ImportError(
            "FAISS retrieval requires faiss-cpu; install it with "
            "`pip install faiss-cpu`."
        ) from exc
    return faiss


class FaissRetriever:
    """Build and query a FAISS IndexFlatIP backed by original chunk records."""

    def __init__(
        self,
        index_path: str | Path = DEFAULT_INDEX_PATH,
        embedder: Embedder | Any | None = None,
    ) -> None:
        self.index_path = Path(index_path)
        self.embedder = embedder
        self.chunks: list[dict[str, Any]] = []
        self._index: Any | None = None
        self._dimension = 0

    def _get_embedder(self) -> Embedder | Any:
        if self.embedder is None:
            self.embedder = Embedder()
        return self.embedder

    def build(self, chunks: Sequence[dict[str, Any]]) -> None:
        """Index chunk dictionaries as-is, preserving their source row order."""
        copied_chunks = [dict(chunk) for chunk in chunks]
        for index, chunk in enumerate(copied_chunks):
            if not isinstance(chunk.get("text"), str):
                raise ValueError(f"Chunk at position {index} must have string text")
            paper_id = chunk.get("arxiv_id")
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise ValueError(
                    f"Chunk at position {index} must have a non-empty arxiv_id"
                )

        if not copied_chunks:
            self.chunks = []
            self._index = None
            self._dimension = 0
            LOGGER.info("Built empty FAISS index")
            return

        vectors = np.asarray(
            self._get_embedder().embed_documents(
                [chunk["text"] for chunk in copied_chunks]
            ),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(copied_chunks):
            raise ValueError(
                "Embedder must return one two-dimensional vector per chunk"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding vectors must contain only finite values")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms[norms > 0], 1.0, atol=1e-4):
            raise ValueError("Embedder must return L2-normalized document vectors")

        faiss = _load_faiss()
        self._dimension = int(vectors.shape[1])
        self._index = faiss.IndexFlatIP(self._dimension)
        if vectors.shape[0]:
            self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.chunks = copied_chunks
        LOGGER.info("Built FAISS index for %d chunks", len(self.chunks))

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """Return the top-k chunks, preserving original fields and adding rank data."""
        if k <= 0 or not query.strip() or self._index is None or not self.chunks:
            return []
        query_vector = np.asarray(
            self._get_embedder().embed_query(query), dtype=np.float32
        ).reshape(1, -1)
        if query_vector.shape[1] != self._dimension:
            raise ValueError(
                "Query embedding dimension does not match the stored FAISS index"
            )
        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding must contain only finite values")
        norm = float(np.linalg.norm(query_vector))
        if norm == 0:
            return []
        query_vector /= norm

        scores, indices = self._index.search(
            np.ascontiguousarray(query_vector), min(k, len(self.chunks))
        )
        results = []
        for rank, (score, chunk_index) in enumerate(
            zip(scores[0], indices[0]), start=1
        ):
            if chunk_index < 0:
                continue
            results.append(
                {
                    **self.chunks[int(chunk_index)],
                    "score": float(score),
                    "rank": rank,
                    "source": "faiss",
                }
            )
        return results

    def search_papers(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """Return top-k distinct papers as ranked chunk-result dictionaries."""
        if k <= 0 or not query.strip() or self._index is None:
            return []
        chunk_results = self.search(query, k=len(self.chunks))
        paper_results = []
        seen_papers: set[str] = set()
        for result in chunk_results:
            paper_id = str(result["arxiv_id"])
            if paper_id in seen_papers:
                continue
            seen_papers.add(paper_id)
            result["rank"] = len(paper_results) + 1
            paper_results.append(result)
            if len(paper_results) >= k:
                break
        return paper_results

    def save(self, path: str | Path | None = None) -> Path:
        """Save the FAISS index and its original chunk list in one NPZ file."""
        target = Path(path) if path is not None else self.index_path
        if self._index is not None and self._index.ntotal != len(self.chunks):
            raise ValueError("FAISS index and chunk count differ; rebuild before saving")
        faiss = _load_faiss()
        serialized_index = (
            faiss.serialize_index(self._index)
            if self._index is not None
            else np.empty(0, dtype=np.uint8)
        )
        chunks_json = json.dumps(
            self.chunks, ensure_ascii=False, separators=(",", ":")
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            np.savez_compressed(
                stream,
                format_version=np.asarray(_FORMAT_VERSION),
                dimension=np.asarray(self._dimension),
                chunk_count=np.asarray(len(self.chunks)),
                index=np.asarray(serialized_index, dtype=np.uint8),
                chunks=np.asarray(chunks_json),
            )
        self.index_path = target
        LOGGER.info("Saved FAISS index and %d chunks to %s", len(self.chunks), target)
        return target

    def load(self, path: str | Path | None = None) -> FaissRetriever:
        """Load a persisted index, rejecting unsupported or inconsistent data."""
        target = Path(path) if path is not None else self.index_path
        try:
            with np.load(target, allow_pickle=False) as saved:
                if int(saved["format_version"].item()) != _FORMAT_VERSION:
                    raise ValueError(f"Unsupported FAISS index format: {target}")
                dimension = int(saved["dimension"].item())
                expected_count = int(saved["chunk_count"].item())
                chunks = json.loads(str(saved["chunks"].item()))
                serialized_index = np.asarray(saved["index"], dtype=np.uint8)
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid or unreadable FAISS index file: {target}") from exc

        if not isinstance(chunks, list) or not all(
            isinstance(chunk, dict) for chunk in chunks
        ):
            raise ValueError(f"Invalid chunk list in FAISS index: {target}")
        if expected_count != len(chunks):
            raise ValueError(
                f"FAISS index metadata says {expected_count} chunks, "
                f"but {len(chunks)} chunks were saved: {target}"
            )
        if expected_count == 0:
            if serialized_index.size:
                raise ValueError(f"Unexpected FAISS vectors for empty chunk list: {target}")
            self._index = None
        else:
            if not serialized_index.size:
                raise ValueError(f"FAISS index data is missing: {target}")
            faiss = _load_faiss()
            self._index = faiss.deserialize_index(
                np.ascontiguousarray(serialized_index)
            )
            if self._index.ntotal != len(chunks):
                raise ValueError(
                    f"FAISS index contains {self._index.ntotal} vectors but "
                    f"{len(chunks)} chunks were saved: {target}"
                )
            if self._index.d != dimension:
                raise ValueError(
                    f"FAISS index dimension {self._index.d} does not match "
                    f"saved dimension {dimension}: {target}"
                )

        self.chunks = chunks
        self._dimension = dimension
        self.index_path = target
        LOGGER.info("Loaded FAISS index for %d chunks from %s", len(chunks), target)
        return self
