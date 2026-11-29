# Part 2 | Owner: Member 2 | Module: Embedding model
"""Sentence-transformer embeddings with normalized vectors and a local cache."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from researchmind.config import EMBEDDING_CACHE_PATH

LOGGER = logging.getLogger(__name__)
DEFAULT_CACHE_PATH = EMBEDDING_CACHE_PATH
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _configured_model_name() -> str:
    """Read the embedding model name from the shared project configuration."""
    try:
        config = importlib.import_module("researchmind.config")
    except ModuleNotFoundError as exc:
        if exc.name != "researchmind.config":
            raise
        raise RuntimeError(
            "Embedding model configuration is missing; ask Member 4 to add "
            "EMBEDDING_MODEL_NAME to researchmind/config.py."
        ) from exc
    model_name = getattr(config, "EMBEDDING_MODEL_NAME", None)
    if not isinstance(model_name, str) or not model_name.strip():
        raise RuntimeError(
            "Ask Member 4 to add a non-empty EMBEDDING_MODEL_NAME to "
            "researchmind/config.py."
        )
    return model_name


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return float32 vectors with unit L2 norm (zero vectors remain zero)."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("Embeddings must be a one- or two-dimensional array")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.divide(matrix, norms, out=matrix, where=norms > 0)
    return matrix


def _is_out_of_memory(exc: RuntimeError) -> bool:
    message = str(exc).casefold()
    return "out of memory" in message or "cuda error: memory" in message


class Embedder:
    """Encode document and query text with a cached sentence-transformer model.

    SentenceTransformer truncates tokenized inputs to its configured
    ``max_seq_length``. Cache entries are keyed by model and the complete,
    ordered text list, so changed rows or row order cannot reuse stale vectors.
    """

    def __init__(
        self,
        model_name: str | None = None,
        cache_path: str | Path = DEFAULT_CACHE_PATH,
        model: Any | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name or (
            getattr(model, "model_name", None) if model is not None else None
        ) or _configured_model_name()
        self.cache_path = Path(cache_path)
        self.device = device or self._select_device()
        self.model = model
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Embedding requires sentence-transformers; install it with "
                    "`pip install sentence-transformers`."
                ) from exc
            self.model = SentenceTransformer(self.model_name, device=self.device)
        LOGGER.info("Loaded embedding model %s on %s", self.model_name, self.device)

    @staticmethod
    def _select_device() -> str:
        """Select CUDA when PyTorch can use it, otherwise CPU."""
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _fingerprint(self, texts: Sequence[str]) -> str:
        encoded = json.dumps(
            {"model": self.model_name, "texts": list(texts)},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _encode(
        self, texts: Sequence[str], batch_size: int, show_progress: bool
    ) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if not texts:
            dimension = self.model.get_sentence_embedding_dimension()
            return np.empty((0, int(dimension)), dtype=np.float32)

        model_inputs = [text if text.strip() else " " for text in texts]
        current_batch_size = batch_size
        while True:
            try:
                encoded = self.model.encode(
                    model_inputs,
                    batch_size=current_batch_size,
                    show_progress_bar=show_progress,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                )
                vectors = _normalize_vectors(np.asarray(encoded))
                if vectors.shape[0] != len(texts):
                    raise ValueError(
                        "Embedding model returned a different number of vectors "
                        "than input texts"
                    )
                return vectors
            except RuntimeError as exc:
                if not _is_out_of_memory(exc):
                    raise
                if self.device == "cuda" and current_batch_size > 1:
                    current_batch_size = max(1, current_batch_size // 2)
                    LOGGER.warning(
                        "GPU out of memory while embedding; retrying with batch "
                        "size %d",
                        current_batch_size,
                    )
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except ImportError:
                        pass
                    continue
                if self.device == "cuda":
                    LOGGER.warning(
                        "GPU out of memory at batch size 1; retrying embeddings "
                        "on CPU"
                    )
                    self.model.to("cpu")
                    self.device = "cpu"
                    current_batch_size = 1
                    continue
                raise

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Embed documents in input order, using the cache when it matches."""
        normalized_texts = [text if isinstance(text, str) else str(text) for text in texts]
        fingerprint = self._fingerprint(normalized_texts)
        if self.cache_path.is_file():
            try:
                with np.load(self.cache_path, allow_pickle=False) as cache:
                    cached_fingerprint = str(cache["fingerprint"].item())
                    cached_vectors = np.asarray(cache["vectors"], dtype=np.float32)
                expected_dimension = int(
                    self.model.get_sentence_embedding_dimension()
                )
                if (
                    cached_fingerprint == fingerprint
                    and cached_vectors.shape
                    == (len(normalized_texts), expected_dimension)
                ):
                    LOGGER.info("Using %d cached document embeddings", len(texts))
                    return _normalize_vectors(cached_vectors)
                LOGGER.info(
                    "Embedding cache is stale (row count, content, order, or model changed)"
                )
            except (EOFError, OSError, KeyError, ValueError, zipfile.BadZipFile):
                LOGGER.warning("Ignoring invalid embedding cache at %s", self.cache_path)

        vectors = self._encode(normalized_texts, batch_size, show_progress)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.cache_path.with_name(self.cache_path.name + ".tmp")
        try:
            with temporary_path.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    fingerprint=np.asarray(fingerprint),
                    vectors=vectors,
                )
            os.replace(temporary_path, self.cache_path)
        except OSError:
            LOGGER.exception("Failed to write embedding cache at %s", self.cache_path)
            raise
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query; add the BGE retrieval instruction to queries only."""
        dimension = int(self.model.get_sentence_embedding_dimension())
        if not query.strip():
            return np.zeros(dimension, dtype=np.float32)
        query_text = query
        if self.model_name.casefold().startswith("baai/bge-"):
            query_text = _BGE_QUERY_PREFIX + query
        return self._encode([query_text], batch_size=1, show_progress=False)[0]
