"""Evidence-grounded answer synthesis node for LangGraph workflows.

M3 implementation (2025)
------------------------
Enhancements over baseline:
  - Evidence validation before generation.
  - Citation ID assignment and stable citation mapping.
  - Task-type detection from query and plan (qa, comparative, methodology, etc.).
  - Token budget enforcement via prompts.trim_passages_to_budget().
  - Structured SynthesisResult output (answer, citations, evidence_ids,
    insufficient_evidence, warnings, generation_status).
  - Robust handling of empty/malformed LLM output.
  - Full backwards compatibility with M4's WorkflowState (passes answer and
    synthesis_seconds as before; also sets citations and evidence_ids).

Public interface (preserved from baseline):
  - SynthesisAgent(llm) callable; accepts state dict; returns dict.
  - ChatGenerator protocol unchanged.
  - _NO_EVIDENCE_ANSWER constant unchanged.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from researchmind.llm.model import LocalLLM
from researchmind.llm.prompts import build_evidence_messages, trim_passages_to_budget
from researchmind.schemas import build_citation_map, make_citation_id

LOGGER = logging.getLogger(__name__)

_NO_EVIDENCE_ANSWER = "No retrieved evidence passages were available to support an answer."
_INLINE_CITATION_PATTERN = re.compile(r"\[\d+\]")

# Token budget for context window (conservative, in estimated tokens).
# Leaves room for max_tokens output and system/user scaffolding.
# Configurable without touching M4's WorkflowState or M2's QueryRequest.
_DEFAULT_TOKEN_BUDGET = 1800


def _configured_token_budget() -> int:
    """Read the optional RESEARCHMIND_LLM_TOKEN_BUDGET override safely."""
    raw = os.environ.get("RESEARCHMIND_LLM_TOKEN_BUDGET")
    if raw is None:
        return _DEFAULT_TOKEN_BUDGET
    try:
        value = int(raw)
    except ValueError:
        LOGGER.warning(
            "Invalid RESEARCHMIND_LLM_TOKEN_BUDGET=%r; using %d", raw, _DEFAULT_TOKEN_BUDGET
        )
        return _DEFAULT_TOKEN_BUDGET
    if value <= 0:
        LOGGER.warning("Non-positive token budget %d; using %d", value, _DEFAULT_TOKEN_BUDGET)
        return _DEFAULT_TOKEN_BUDGET
    return value


# M1 planner emits `intent` values: lookup / comparison / multi_aspect.
# Keep `task_type` support for forward compatibility.
_INTENT_TO_TASK: dict[str, str] = {
    "comparison": "comparative",
    "multi_aspect": "qa",
    "lookup": "qa",
}

# Task-type keywords for auto-detecting the appropriate prompt template.
_TASK_KEYWORDS: dict[str, list[str]] = {
    "comparative": [
        "compare",
        "comparison",
        "versus",
        "vs.",
        "difference",
        "differ",
        "contrast",
        "both",
        "each",
        "which is better",
    ],
    "methodology": [
        "method",
        "approach",
        "technique",
        "algorithm",
        "architecture",
        "how does",
        "how do",
        "mechanism",
        "procedure",
    ],
    "dataset": [
        "dataset",
        "data set",
        "corpus",
        "benchmark",
        "training data",
        "evaluation data",
        "data collection",
    ],
    "results": [
        "result",
        "performance",
        "accuracy",
        "score",
        "metric",
        "outperform",
        "achieve",
        "report",
        "experiment",
    ],
    "limitations": [
        "limitation",
        "weakness",
        "shortcoming",
        "constraint",
        "drawback",
        "fail",
        "unable",
    ],
    "gaps": [
        "future work",
        "research gap",
        "open problem",
        "unexplored",
        "not yet",
        "yet to be",
    ],
    "summarization": [
        "summarize",
        "summary",
        "overview",
        "describe",
        "what is",
        "explain",
        "tell me about",
    ],
}


class ChatGenerator(Protocol):
    """Interface for the local model used by the synthesis node."""

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Return a response generated from the supplied chat messages."""
        ...


def _detect_task(query: str) -> str:
    """Heuristically detect the best prompt template for the user's query."""
    lower = query.lower()
    for task, keywords in _TASK_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return task
    return "qa"


def _assign_citation_ids(
    passages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return passages with stable citation_id fields assigned (1-based)."""
    labelled: list[dict[str, Any]] = []
    for index, passage in enumerate(passages, start=1):
        p = dict(passage)
        if not isinstance(p.get("citation_id"), str) or not str(p.get("citation_id")).strip():
            p["citation_id"] = make_citation_id(index)
        labelled.append(p)
    return labelled


def _validate_passages(
    passages: Sequence[Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (valid_passages, warning_messages).

    Skips passages missing text or with non-string text.
    """
    valid: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, passage in enumerate(passages, start=1):
        if not isinstance(passage, Mapping):
            warnings.append(f"Passage {index} skipped: not a mapping.")
            continue
        text = passage.get("text")
        if not isinstance(text, str) or not text.strip():
            cid = passage.get("chunk_id", f"passage-{index}")
            warnings.append(f"Passage {cid} skipped: missing or empty text.")
            continue
        valid.append(dict(passage))
    return valid, warnings


class SynthesisAgent:
    """Build an evidence-grounded prompt and return a graph state update."""

    def __init__(self, llm: ChatGenerator | None = None) -> None:
        self._llm = llm

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Return the answer and synthesis duration for the current graph state."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")

        question = self._question(state)
        raw_passages = state.get("passages", [])
        if not isinstance(raw_passages, Sequence) or isinstance(
            raw_passages, (str, bytes, bytearray)
        ):
            raise TypeError("state passages must be a sequence")

        started = time.perf_counter()

        # --- No evidence: return honest no-evidence answer ---
        if not raw_passages:
            return {
                "answer": _NO_EVIDENCE_ANSWER,
                "citations": {},
                "evidence_ids": [],
                "insufficient_evidence": True,
                "warnings": [],
                "generation_status": "no_evidence",
                "synthesis_seconds": time.perf_counter() - started,
            }

        # --- Validate passages ---
        valid_passages, validation_warnings = _validate_passages(raw_passages)
        if not valid_passages:
            return {
                "answer": _NO_EVIDENCE_ANSWER,
                "citations": {},
                "evidence_ids": [],
                "insufficient_evidence": True,
                "warnings": validation_warnings,
                "generation_status": "no_evidence",
                "synthesis_seconds": time.perf_counter() - started,
            }

        # --- Assign stable citation IDs ---
        labelled_passages = _assign_citation_ids(valid_passages)

        # --- Apply token budget ---
        token_budget = int(state.get("token_budget", _configured_token_budget()))
        trimmed, budget_warnings = trim_passages_to_budget(
            labelled_passages,
            token_budget=token_budget,
            question=question,
        )
        all_warnings = validation_warnings + budget_warnings
        if not trimmed:
            return {
                "answer": _NO_EVIDENCE_ANSWER,
                "citations": {},
                "evidence_ids": [],
                "insufficient_evidence": True,
                "warnings": all_warnings + ["All passages were trimmed by token budget."],
                "generation_status": "no_evidence",
                "synthesis_seconds": time.perf_counter() - started,
            }

        # --- Detect task type ---
        # Prefer an explicit task_type, then M1's real planner `intent`,
        # then fall back to keyword detection on the question.
        plan = state.get("plan") or {}
        task_hint = plan.get("task_type") if isinstance(plan, Mapping) else None
        if not isinstance(task_hint, str):
            intent = plan.get("intent") if isinstance(plan, Mapping) else None
            task_hint = _INTENT_TO_TASK.get(intent) if isinstance(intent, str) else None
        task = task_hint if isinstance(task_hint, str) else _detect_task(question)

        # --- Build messages and generate ---
        messages = build_evidence_messages(question, trimmed, task=task)
        if self._llm is None:
            self._llm = LocalLLM()

        try:
            answer = self._llm.generate(messages)
        except Exception as exc:  # noqa: BLE001 - any LLM failure must become a structured result
            LOGGER.warning("LLM generation failed: %s", exc)
            return {
                "answer": f"Answer generation failed: {exc}",
                "citations": {},
                "evidence_ids": [],
                "insufficient_evidence": True,
                "warnings": all_warnings + [str(exc)],
                "generation_status": "error",
                "synthesis_seconds": time.perf_counter() - started,
            }

        if not isinstance(answer, str):
            raise TypeError("synthesizer must return a string")
        if not answer.strip():
            raise ValueError("synthesizer returned an empty answer")

        # --- Build citation map ---
        citation_map = build_citation_map(trimmed)
        unknown_citations = sorted(
            set(_INLINE_CITATION_PATTERN.findall(answer)) - set(citation_map)
        )
        if unknown_citations:
            LOGGER.warning(
                "Synthesis returned citation IDs absent from retrieved evidence: %s",
                unknown_citations,
            )
            warning = "Model returned citation IDs absent from retrieved evidence: " + ", ".join(
                unknown_citations
            )
            return {
                "answer": (
                    "I could not produce an answer with valid citations. "
                    "Please retry or broaden the question."
                ),
                "citations": {},
                "evidence_ids": [],
                "insufficient_evidence": True,
                "warnings": all_warnings + [warning],
                "generation_status": "error",
                "synthesis_seconds": time.perf_counter() - started,
            }
        evidence_ids = [str(p.get("chunk_id", "")) for p in trimmed if p.get("chunk_id")]

        return {
            "answer": answer.strip(),
            "citations": {k: dict(v) for k, v in citation_map.items()},
            "evidence_ids": evidence_ids,
            "insufficient_evidence": False,
            "warnings": all_warnings,
            "generation_status": "success",
            "synthesis_seconds": time.perf_counter() - started,
        }

    @staticmethod
    def _question(state: Mapping[str, Any]) -> str:
        for key in ("query", "user_query", "question"):
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())
        raise ValueError("state is missing a non-empty query")
