"""Evidence-grounded answer synthesis node for LangGraph workflows."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from researchmind.llm.model import LocalLLM
from researchmind.llm.prompts import build_evidence_messages

_NO_EVIDENCE_ANSWER = (
    "No retrieved evidence passages were available to support an answer."
)


class ChatGenerator(Protocol):
    """Interface for the local model used by the synthesis node."""

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Return a response generated from the supplied chat messages."""
        ...


class SynthesisAgent:
    """Build an evidence-grounded prompt and return a graph state update."""

    def __init__(self, llm: ChatGenerator | None = None) -> None:
        self._llm = llm

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Return the answer and synthesis duration for the current graph state."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")

        question = self._question(state)
        passages = state.get("passages", [])
        if not isinstance(passages, Sequence) or isinstance(
            passages, (str, bytes, bytearray)
        ):
            raise TypeError("state passages must be a sequence")

        started = time.perf_counter()
        if not passages:
            return {
                "answer": _NO_EVIDENCE_ANSWER,
                "synthesis_seconds": time.perf_counter() - started,
            }

        messages = build_evidence_messages(question, passages)
        if self._llm is None:
            self._llm = LocalLLM()
        answer = self._llm.generate(messages)
        if not isinstance(answer, str):
            raise TypeError("synthesizer must return a string")
        if not answer.strip():
            raise ValueError("synthesizer returned an empty answer")

        return {
            "answer": answer.strip(),
            "synthesis_seconds": time.perf_counter() - started,
        }

    @staticmethod
    def _question(state: Mapping[str, Any]) -> str:
        for key in ("query", "user_query", "question"):
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())
        raise ValueError("state is missing a non-empty query")