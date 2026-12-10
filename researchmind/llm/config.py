"""Configuration for the optional local GGUF language model.

Supported environment variables (all optional except RESEARCHMIND_GGUF_MODEL):

  RESEARCHMIND_GGUF_MODEL            Path to the .gguf model file (required)
  RESEARCHMIND_LLM_N_CTX             Context window size in tokens  (default 4096)
  RESEARCHMIND_LLM_N_THREADS         CPU thread count               (default: min(4, cpu_count))
  RESEARCHMIND_LLM_N_GPU_LAYERS      GPU offload layers, -1=all    (default 0)
  RESEARCHMIND_LLM_N_BATCH           Prompt-eval batch size         (default 512)
  RESEARCHMIND_LLM_MAX_TOKENS        Max new tokens per generation  (default 1024)
  RESEARCHMIND_LLM_PROMPT_BUDGET     Max prompt tokens before trimming (0 = auto)
  RESEARCHMIND_LLM_TEMPERATURE       Sampling temperature           (default 0.7)
  RESEARCHMIND_LLM_TOP_P             Nucleus sampling p             (default 0.9)
  RESEARCHMIND_LLM_TOP_K             Top-k sampling                 (default 40)
  RESEARCHMIND_LLM_PRESENCE_PENALTY  Presence penalty               (default 1.1)
  RESEARCHMIND_LLM_REPEAT_PENALTY    Repetition penalty             (default 1.1)
  RESEARCHMIND_LLM_SEED              RNG seed (-1 = random)         (default -1)
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LocalLLMConfig:
    """Runtime settings for a llama.cpp-compatible GGUF model."""

    model_path: Path
    n_ctx: int = 2048
    n_threads: int = field(default_factory=lambda: min(4, max(1, os.cpu_count() or 1)))
    n_gpu_layers: int = 0
    n_batch: int = 512
    max_tokens: int = 256
    prompt_budget: int = 0
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 1.5
    repeat_penalty: float = 1.1
    seed: int = -1

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        if self.n_ctx <= 0:
            raise ValueError("n_ctx must be greater than zero")
        if self.n_threads <= 0:
            raise ValueError("n_threads must be greater than zero")
        if self.n_gpu_layers < -1:
            raise ValueError("n_gpu_layers must be -1 or greater")
        if self.n_batch <= 0:
            raise ValueError("n_batch must be greater than zero")
        if self.max_tokens <= 0 or self.max_tokens >= self.n_ctx:
            raise ValueError("max_tokens must be greater than zero and less than n_ctx")
        if self.prompt_budget < 0:
            raise ValueError("prompt_budget must be zero or greater")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be greater than zero and at most one")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not math.isfinite(self.presence_penalty) or not 0 <= self.presence_penalty <= 2:
            raise ValueError("presence_penalty must be between zero and two")
        if not math.isfinite(self.repeat_penalty) or not 0 <= self.repeat_penalty <= 4:
            raise ValueError("repeat_penalty must be between zero and four")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> LocalLLMConfig:
        """Create settings from RESEARCHMIND_LLM_* environment variables."""
        values = os.environ if environ is None else environ
        model_path = values.get("RESEARCHMIND_GGUF_MODEL", "").strip()
        if not model_path:
            raise ValueError("Set RESEARCHMIND_GGUF_MODEL to the path of a local GGUF model.")

        def integer(name: str, default: int) -> int:
            raw_value = values.get(name)
            if raw_value is None:
                return default
            try:
                return int(raw_value)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc

        def floating(name: str, default: float) -> float:
            raw_value = values.get(name)
            if raw_value is None:
                return default
            try:
                return float(raw_value)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number") from exc

        return cls(
            model_path=Path(model_path),
            n_ctx=integer("RESEARCHMIND_LLM_N_CTX", 2048),
            n_threads=integer(
                "RESEARCHMIND_LLM_N_THREADS",
                min(4, max(1, os.cpu_count() or 1)),
            ),
            n_gpu_layers=integer("RESEARCHMIND_LLM_N_GPU_LAYERS", 0),
            n_batch=integer("RESEARCHMIND_LLM_N_BATCH", 512),
            max_tokens=integer("RESEARCHMIND_LLM_MAX_TOKENS", 256),
            prompt_budget=integer("RESEARCHMIND_LLM_PROMPT_BUDGET", 0),
            temperature=floating("RESEARCHMIND_LLM_TEMPERATURE", 0.7),
            top_p=floating("RESEARCHMIND_LLM_TOP_P", 0.8),
            top_k=integer("RESEARCHMIND_LLM_TOP_K", 20),
            presence_penalty=floating("RESEARCHMIND_LLM_PRESENCE_PENALTY", 1.5),
            repeat_penalty=floating("RESEARCHMIND_LLM_REPEAT_PENALTY", 1.1),
            seed=integer("RESEARCHMIND_LLM_SEED", -1),
        )
