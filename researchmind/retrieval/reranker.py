# Part 2 | Owner: Member 2 | Module: Cross-encoder reranker
"""Cross-encoder scoring for reranking a small retrieved candidate set."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


def _configured_model_name() -> str:
    """Read the reranker model name from the shared project configuration."""
    try:
        config = importlib.import_module("researchmind.config")
    except ModuleNotFoundError as exc:
        if exc.name != "researchmind.config":
            raise
        raise RuntimeError(
            "Reranker model configuration is missing; ask Member 4 to add "
            "RERANKER_MODEL_NAME to researchmind/config.py."
        ) from exc
    model_name = getattr(config, "RERANKER_MODEL_NAME", None)
    if not isinstance(model_name, str) or not model_name.strip():
        raise RuntimeError(
            "Ask Member 4 to add a non-empty RERANKER_MODEL_NAME to "
            "researchmind/config.py."
        )
    return model_name


def _is_out_of_memory(exc: RuntimeError) -> bool:
    message = str(exc).casefold()
    return "out of memory" in message or "cuda error: memory" in message


class CrossEncoderReranker:
    """Rerank candidates by jointly scoring each query and candidate text."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        model: Any | None = None,
        device: str | None = None,
    ) -> None:
        if batch_size is None:
            from researchmind.config import RERANKER_BATCH_SIZE

            batch_size = RERANKER_BATCH_SIZE
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        self.model_name = model_name or (
            getattr(model, "model_name", None) if model is not None else None
        ) or _configured_model_name()
        self.batch_size = batch_size
        self.device = device or self._select_device()
        self.model = model
        if self.model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "Cross-encoder reranking requires sentence-transformers; "
                    "install it with `pip install sentence-transformers`."
                ) from exc
            self.model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,
            )
        LOGGER.info("Loaded cross-encoder %s on %s", self.model_name, self.device)

    @staticmethod
    def _select_device() -> str:
        """Select CUDA when PyTorch can use it, otherwise CPU."""
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        current_batch_size = min(self.batch_size, len(pairs))
        while True:
            try:
                scores = self.model.predict(
                    pairs,
                    batch_size=current_batch_size,
                    show_progress_bar=False,
                )
                return np.asarray(scores, dtype=np.float64).reshape(-1)
            except RuntimeError as exc:
                if not _is_out_of_memory(exc):
                    raise
                if self.device == "cuda" and current_batch_size > 1:
                    current_batch_size = max(1, current_batch_size // 2)
                    LOGGER.warning(
                        "GPU out of memory while reranking; retrying with batch "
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
                        "GPU out of memory at batch size 1; retrying reranking "
                        "on CPU"
                    )
                    self.model.to("cpu")
                    self.device = "cpu"
                    current_batch_size = 1
                    continue
                raise

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Rerank candidate records, preserving fields and storing prior scores."""
        if top_n <= 0 or not candidates:
            return []
        pairs = [
            (query, candidate.get("text", "") or "")
            for candidate in candidates
        ]
        scores = self._predict(pairs)
        if len(scores) != len(candidates):
            raise ValueError(
                "Cross-encoder returned a different number of scores than candidates"
            )
        if not np.isfinite(scores).all():
            raise ValueError("Cross-encoder scores must be finite")

        ordered_indices = sorted(
            range(len(candidates)),
            key=lambda index: (-float(scores[index]), index),
        )[:top_n]
        results = []
        for rank, index in enumerate(ordered_indices, start=1):
            candidate = candidates[index]
            results.append(
                {
                    **candidate,
                    "prior_score": candidate.get("score"),
                    "score": float(scores[index]),
                    "rank": rank,
                    "source": "reranked",
                }
            )
        return results
