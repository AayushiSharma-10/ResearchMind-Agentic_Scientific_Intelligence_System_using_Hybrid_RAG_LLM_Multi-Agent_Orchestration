"""Tests for the graph-compatible evidence synthesis node."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from researchmind.agents.synthesis_agent import SynthesisAgent


class FakeLLM:
    def __init__(self, answer: str = "Supported answer [1]") -> None:
        self.answer = answer
        self.messages: list[dict[str, str]] | None = None

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        self.messages = [dict(message) for message in messages]
        return self.answer


def test_synthesis_agent_generates_from_cited_passages() -> None:
    llm = FakeLLM()
    agent = SynthesisAgent(llm)

    result = agent(
        {
            "query": "What method combines ranked results?",
            "passages": [
                {
                    "citation_id": "[1]",
                    "arxiv_id": "paper-1",
                    "text": "Reciprocal rank fusion combines ranked results.",
                }
            ],
        }
    )

    assert result["answer"] == "Supported answer [1]"
    assert result["synthesis_seconds"] >= 0
    assert llm.messages is not None
    assert "What method combines ranked results?" in llm.messages[1]["content"]
    assert "[1]" in llm.messages[1]["content"]
    assert (
        "Reciprocal rank fusion combines ranked results."
        in llm.messages[1]["content"]
    )


def test_synthesis_agent_returns_explicit_answer_without_evidence() -> None:
    llm = FakeLLM()
    agent = SynthesisAgent(llm)

    result = agent({"question": "What does the corpus show?", "passages": []})

    assert "No retrieved evidence" in result["answer"]
    assert result["synthesis_seconds"] >= 0
    assert llm.messages is None


def test_synthesis_agent_rejects_missing_question_and_invalid_passages() -> None:
    agent = SynthesisAgent(FakeLLM())

    with pytest.raises(ValueError, match="query"):
        agent({"passages": []})
    with pytest.raises(TypeError, match="passages"):
        agent({"query": "Question", "passages": "not a sequence of passages"})


def test_synthesis_agent_rejects_empty_model_answer() -> None:
    agent = SynthesisAgent(FakeLLM("  "))

    with pytest.raises(ValueError, match="empty answer"):
        agent(
            {
                "query": "Question",
                "passages": [{"citation_id": "[1]", "text": "Evidence."}],
            }
        )
