"""Configuration for the optional local GGUF language model."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LocalLLMConfig:
    """Runtime settings for a llama.cpp-compatible GGUF model."""

    model_path: Path
    n_ctx: int = 2048
    n_threads: int = min(4, max(1, os.cpu_count() or 1))
    n_gpu_layers: int = 0
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 1.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        if self.n_ctx <= 0:
            raise ValueError("n_ctx must be greater than zero")
        if self.n_threads <= 0:
            raise ValueError("n_threads must be greater than zero")
        if self.n_gpu_layers < -1:
            raise ValueError("n_gpu_layers must be -1 or greater")
        if self.max_tokens <= 0 or self.max_tokens >= self.n_ctx:
            raise ValueError("max_tokens must be greater than zero and less than n_ctx")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be greater than zero and at most one")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not math.isfinite(self.presence_penalty) or not 0 <= self.presence_penalty <= 2:
            raise ValueError("presence_penalty must be between zero and two")

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> LocalLLMConfig:
        """Create settings from RESEARCHMIND_LLM_* environment variables."""
        values = os.environ if environ is None else environ
        model_path = values.get("RESEARCHMIND_GGUF_MODEL", "").strip()
        if not model_path:
            raise ValueError(
                "Set RESEARCHMIND_GGUF_MODEL to the path of a local GGUF model."
            )

        def integer(name: str, default: int) -> int:
            raw_value = values.get(name)
            if raw_value is None:
                return default
            try:
                return int(raw_value)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc

        raw_temperature = values.get("RESEARCHMIND_LLM_TEMPERATURE")
        try:
            temperature = float(raw_temperature) if raw_temperature is not None else 0.7
        except ValueError as exc:
            raise ValueError("RESEARCHMIND_LLM_TEMPERATURE must be a number") from exc
        raw_top_p = values.get("RESEARCHMIND_LLM_TOP_P")
        try:
            top_p = float(raw_top_p) if raw_top_p is not None else 0.8
        except ValueError as exc:
            raise ValueError("RESEARCHMIND_LLM_TOP_P must be a number") from exc
        raw_presence_penalty = values.get("RESEARCHMIND_LLM_PRESENCE_PENALTY")
        try:
            presence_penalty = (
                float(raw_presence_penalty)
                if raw_presence_penalty is not None
                else 1.5
            )
        except ValueError as exc:
            raise ValueError(
                "RESEARCHMIND_LLM_PRESENCE_PENALTY must be a number"
            ) from exc

        return cls(
            model_path=Path(model_path),
            n_ctx=integer("RESEARCHMIND_LLM_N_CTX", 2048),
            n_threads=integer(
                "RESEARCHMIND_LLM_N_THREADS",
                min(4, max(1, os.cpu_count() or 1)),
            ),
            n_gpu_layers=integer("RESEARCHMIND_LLM_N_GPU_LAYERS", 0),
            max_tokens=integer("RESEARCHMIND_LLM_MAX_TOKENS", 256),
            temperature=temperature,
            top_p=top_p,
            top_k=integer("RESEARCHMIND_LLM_TOP_K", 20),
            presence_penalty=presence_penalty,
        )