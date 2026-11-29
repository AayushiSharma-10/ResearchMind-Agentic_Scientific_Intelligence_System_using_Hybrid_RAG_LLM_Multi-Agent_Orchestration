"""Lazy llama.cpp wrapper for local GGUF chat-completion models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from researchmind.llm.config import LocalLLMConfig


class LocalLLM:
    """Generate text with a local GGUF model, loading it on first use."""

    def __init__(self, config: LocalLLMConfig | None = None, model: Any | None = None):
        self.config = config or LocalLLMConfig.from_env()
        self._model = model

    def _load_model(self) -> Any:
        if not self.config.model_path.is_file():
            raise FileNotFoundError(
                f"GGUF model file does not exist: {self.config.model_path}"
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                "Local GGUF inference requires llama-cpp-python. "
                "Install a compatible wheel or follow the platform-specific "
                "installation instructions in README.md."
            ) from exc

        return Llama(
            model_path=str(self.config.model_path),
            n_ctx=self.config.n_ctx,
            n_threads=self.config.n_threads,
            n_gpu_layers=self.config.n_gpu_layers,
            verbose=False,
        )

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a chat response and return its assistant message content."""
        if isinstance(messages, (str, bytes)) or not messages:
            raise ValueError("messages must be a non-empty sequence")
        validated_messages: list[dict[str, str]] = []
        for index, message in enumerate(messages, start=1):
            if not isinstance(message, Mapping):
                raise TypeError(f"message {index} must be a mapping")
            role, content = message.get("role"), message.get("content")
            if not isinstance(role, str):
                raise TypeError(f"message {index} role must be a string")
            if not role.strip():
                raise ValueError(f"message {index} must have a non-empty role")
            if not isinstance(content, str):
                raise TypeError(f"message {index} must have string content")
            validated_messages.append({"role": role, "content": content})

        token_limit = self.config.max_tokens if max_tokens is None else max_tokens
        if isinstance(token_limit, bool) or not isinstance(token_limit, int):
            raise TypeError("max_tokens must be an integer")
        if token_limit <= 0 or token_limit >= self.config.n_ctx:
            raise ValueError("max_tokens must be greater than zero and less than n_ctx")

        sampling_temperature = (
            self.config.temperature if temperature is None else temperature
        )
        if (
            isinstance(sampling_temperature, bool)
            or not isinstance(sampling_temperature, (int, float))
            or not math.isfinite(sampling_temperature)
            or sampling_temperature < 0
        ):
            raise ValueError("temperature must be finite and non-negative")

        if self._model is None:
            self._model = self._load_model()
        response = self._model.create_chat_completion(
            messages=validated_messages,
            max_tokens=token_limit,
            temperature=float(sampling_temperature),
            top_p=self.config.top_p,
            top_k=self.config.top_k,
            presence_penalty=self.config.presence_penalty,
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Local model returned an invalid chat response") from exc
        if not isinstance(content, str):
            raise TypeError("Local model response content must be a string")
        return content.strip()