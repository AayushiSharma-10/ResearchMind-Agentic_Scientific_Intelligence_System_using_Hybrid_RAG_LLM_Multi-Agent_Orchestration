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
    assert "Reciprocal rank fusion combines ranked results." in llm.messages[1]["content"]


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


# ---------------------------------------------------------------------------
# M3 structured-output and grounding tests
# ---------------------------------------------------------------------------


def test_synthesis_returns_structured_citations_and_evidence_ids() -> None:
    llm = FakeLLM("Compared approach A [1] and approach B [2].")
    result = SynthesisAgent(llm)(
        {
            "query": "Compare the two approaches.",
            "passages": [
                {
                    "arxiv_id": "paper-a",
                    "chunk_id": "paper-a::chunk-0",
                    "text": "Approach A details.",
                },
                {
                    "citation_id": "[2]",
                    "arxiv_id": "paper-b",
                    "chunk_id": "paper-b::chunk-1",
                    "text": "Approach B details.",
                },
            ],
        }
    )

    assert result["generation_status"] == "success"
    assert result["insufficient_evidence"] is False
    assert set(result["citations"]) == {"[1]", "[2]"}
    assert result["citations"]["[1]"]["paper_id"] == "paper-a"
    assert result["evidence_ids"] == ["paper-a::chunk-0", "paper-b::chunk-1"]
    assert result["warnings"] == []


def test_synthesis_rejects_citation_ids_not_in_retrieved_evidence() -> None:
    result = SynthesisAgent(FakeLLM("A claim without a source [9]."))(
        {
            "query": "What does the evidence show?",
            "passages": [
                {
                    "arxiv_id": "paper-a",
                    "chunk_id": "paper-a::chunk-0",
                    "text": "The retrieved evidence.",
                }
            ],
        }
    )

    assert result["generation_status"] == "error"
    assert result["insufficient_evidence"] is True
    assert "valid citations" in result["answer"]
    assert "absent from retrieved evidence: [9]" in result["warnings"][0]


def test_synthesis_detects_comparative_task_from_plan() -> None:
    llm = FakeLLM()
    SynthesisAgent(llm)(
        {
            "query": "How do they differ?",
            "plan": {"task_type": "comparative"},
            "passages": [{"text": "Evidence."}],
        }
    )
    assert llm.messages is not None
    assert "Compare the papers" in llm.messages[0]["content"]


def test_synthesis_maps_m1_planner_intent_to_prompt_template() -> None:
    llm = FakeLLM()
    SynthesisAgent(llm)(
        {
            "query": "Compare A and B",
            "plan": {"intent": "comparison", "sub_queries": [], "method": "parallel"},
            "passages": [{"text": "Evidence."}],
        }
    )
    assert llm.messages is not None
    assert "Compare the papers" in llm.messages[0]["content"]


def test_synthesis_flags_no_evidence_when_all_passages_invalid() -> None:
    llm = FakeLLM()
    result = SynthesisAgent(llm)(
        {
            "query": "Question",
            "passages": [{"chunk_id": "c1", "text": "   "}, 123, {"text": ""}],
        }
    )
    assert result["generation_status"] == "no_evidence"
    assert result["insufficient_evidence"] is True
    assert result["warnings"]
    assert llm.messages is None


def test_synthesis_reports_llm_failure_without_crashing() -> None:
    class BrokenLLM:
        def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
            raise RuntimeError("model file missing")

    result = SynthesisAgent(BrokenLLM())({"query": "Question", "passages": [{"text": "Evidence."}]})
    assert result["generation_status"] == "error"
    assert result["insufficient_evidence"] is True
    assert "model file missing" in result["answer"]
    assert "model file missing" in result["warnings"]


def test_synthesis_token_budget_can_be_set_via_environment(monkeypatch) -> None:
    monkeypatch.setenv("RESEARCHMIND_LLM_TOKEN_BUDGET", "550")
    result = SynthesisAgent(FakeLLM())(
        {
            "query": "Question",
            "passages": [
                {"chunk_id": "c1", "text": "A" * 400},
                {"chunk_id": "c2", "text": "B" * 400},
            ],
        }
    )
    assert result["evidence_ids"] == ["c1"]
    assert any("omitted" in warning for warning in result["warnings"])


def test_synthesis_applies_token_budget_and_records_warnings() -> None:
    llm = FakeLLM()
    result = SynthesisAgent(llm)(
        {
            "query": "Question",
            "token_budget": 550,
            "passages": [
                {"chunk_id": "c1", "text": "A" * 400},
                {"chunk_id": "c2", "text": "B" * 400},
            ],
        }
    )
    assert result["generation_status"] == "success"
    assert result["evidence_ids"] == ["c1"]
    assert any("omitted" in warning for warning in result["warnings"])
