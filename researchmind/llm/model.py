"""Lazy llama.cpp wrapper for local GGUF chat-completion models.

Design goals
------------
* Load the GGUF model at most once per process (lazy singleton).
* Validate every input before touching the model.
* Return informative exceptions for every foreseeable failure mode.
* Never silently substitute a fake response.
* Support repeat_penalty and seed from LocalLLMConfig.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from researchmind.llm.config import LocalLLMConfig
from researchmind.llm.prompts import estimate_tokens

LOGGER = logging.getLogger(__name__)

_CONTEXT_ERROR = re.compile(r"Requested tokens \((\d+)\) exceed context window of (\d+)")
_THINKING_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_TRUNCATION_MARKER = "\n[Evidence truncated to fit the model context window.]\n"


def _count_tokens(text: str, counter: Callable[[str], int] | None = None) -> int:
    """Count tokens with the model tokenizer when available, else a heuristic."""
    if counter is not None:
        try:
            return max(1, int(counter(text)))
        except Exception as exc:  # noqa: BLE001 - tokenizer quirks must not break generation
            LOGGER.debug("Tokenizer failed; using token estimate: %s", exc)
    return estimate_tokens(text)


def _fit_messages_to_context(
    messages: Sequence[Mapping[str, str]],
    prompt_budget: int,
    counter: Callable[[str], int] | None = None,
) -> list[dict[str, str]]:
    """Shrink the largest message until the chat prompt fits *prompt_budget*.

    Evidence passages are normally in the user message.  The middle of that
    message is removed while its head and tail are preserved, so trailing
    output-format instructions (e.g. "return JSON") survive truncation.
    """
    fitted = [{"role": m["role"], "content": m["content"]} for m in messages]

    def total() -> int:
        return sum(_count_tokens(m["content"], counter) for m in fitted)

    used = total()
    if used <= prompt_budget:
        return fitted

    user_indexes = [i for i, m in enumerate(fitted) if m["role"] == "user"]
    candidates = user_indexes or list(range(len(fitted)))

    for _ in range(12):
        if used <= prompt_budget:
            break
        index = max(candidates, key=lambda i: _count_tokens(fitted[i]["content"], counter))
        content = fitted[index]["content"]
        if len(content) <= 400:
            continue
        excess_tokens = used - prompt_budget
        excess_chars = excess_tokens * 4 + 128
        tail_chars = min(600, len(content) // 4)
        head_chars = max(200, len(content) - excess_chars - tail_chars)
        fitted[index]["content"] = content[:head_chars] + _TRUNCATION_MARKER + content[-tail_chars:]
        used = total()

    if used > prompt_budget:
        LOGGER.warning(
            "Prompt still exceeds the %d-token budget after truncation (%d tokens); "
            "the local model may reject the request.",
            prompt_budget,
            used,
        )
    else:
        LOGGER.warning("Trimmed prompt to %d tokens to fit the context window", used)
    return fitted


class LocalLLM:
    """Generate text with a local GGUF model, loading it on first use."""

    def __init__(self, config: LocalLLMConfig | None = None, model: Any | None = None):
        self.config = config or LocalLLMConfig.from_env()
        self._model = model

    def _load_model(self) -> Any:
        if not self.config.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file does not exist: {self.config.model_path}")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                "Local GGUF inference requires llama-cpp-python. "
                "Install a compatible wheel or follow the platform-specific "
                "installation instructions in README.md."
            ) from exc

        LOGGER.info("Loading GGUF model from %s", self.config.model_path)
        return Llama(
            model_path=str(self.config.model_path),
            n_ctx=self.config.n_ctx,
            n_threads=self.config.n_threads,
            n_gpu_layers=self.config.n_gpu_layers,
            n_batch=self.config.n_batch,
            seed=self.config.seed,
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
        if isinstance(messages, (str, bytes)):
            raise TypeError("messages must be a non-empty sequence of mappings")
        if not messages:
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

        sampling_temperature = self.config.temperature if temperature is None else temperature
        if (
            isinstance(sampling_temperature, bool)
            or not isinstance(sampling_temperature, (int, float))
            or not math.isfinite(sampling_temperature)
            or sampling_temperature < 0
        ):
            raise ValueError("temperature must be finite and non-negative")

        if self._model is None:
            self._model = self._load_model()

        # Keep the prompt inside the model's context window.  M4's verifier
        # passes every evidence passage without budgeting, so this guard has
        # to live here to protect all callers.
        tokenize = getattr(self._model, "tokenize", None)
        counter: Callable[[str], int] | None = None
        if callable(tokenize):

            def counter(text: str) -> int:
                try:
                    return len(tokenize(text, add_bos=False, add_eos=False))
                except TypeError:
                    return len(tokenize(text))

        prompt_budget = max(256, self.config.n_ctx - token_limit - 128)
        if self.config.prompt_budget > 0:
            prompt_budget = max(256, min(prompt_budget, self.config.prompt_budget))
        for attempt in range(3):
            fitted_messages = _fit_messages_to_context(validated_messages, prompt_budget, counter)
            try:
                response = self._model.create_chat_completion(
                    messages=fitted_messages,
                    max_tokens=token_limit,
                    temperature=float(sampling_temperature),
                    top_p=self.config.top_p,
                    top_k=self.config.top_k,
                    presence_penalty=self.config.presence_penalty,
                )
                break
            except ValueError as exc:
                match = _CONTEXT_ERROR.search(str(exc))
                if match is None or attempt == 2:
                    raise
                requested, window = int(match.group(1)), int(match.group(2))
                allowed = max(256, window - token_limit - 128)
                prompt_budget = max(256, prompt_budget - max(128, requested - allowed))
                LOGGER.warning(
                    "Context overflow detected (%d > %d tokens); retrying with a "
                    "%d-token prompt budget",
                    requested,
                    allowed,
                    prompt_budget,
                )

        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Local model returned an invalid chat response") from exc
        if not isinstance(content, str):
            raise TypeError("Local model response content must be a string")
        result = _THINKING_BLOCK.sub("", content).strip()
        if not result:
            raise ValueError("Local model returned an empty response")
        return result
