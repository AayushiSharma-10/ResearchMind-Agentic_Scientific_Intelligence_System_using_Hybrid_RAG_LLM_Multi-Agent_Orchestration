"""Tests for local-model claim verification and retrieval feedback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from researchmind.agents.verifier_agent import VerifierAgent


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[dict[str, str]] | None = None

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        self.messages = [dict(message) for message in messages]
        assert temperature == 0.0
        return self.response


def test_verifier_accepts_supported_claim_with_known_citation() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"supported",'
        '"evidence_ids":["[1]"],"reason":"The passage directly states this.",'
        '"follow_up_query":""}]}'
    )
    agent = VerifierAgent(llm)

    result = agent(
        {
            "query": "What method combines ranked results?",
            "answer": "Reciprocal rank fusion combines ranked results. [1]",
            "passages": [
                {
                    "citation_id": "[1]",
                    "text": "Reciprocal rank fusion combines ranked results.",
                }
            ],
        }
    )

    assert result["claim_verification"][0]["status"] == "supported"
    assert result["claim_verification"][0]["evidence_ids"] == ["[1]"]
    assert result["missing_evidence_queries"] == []
    assert llm.messages is not None
    assert "Retrieved evidence" in llm.messages[1]["content"]


def test_verifier_downgrades_unknown_citation_and_requests_more_evidence() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"supported",'
        '"evidence_ids":["[9]"],"reason":"Supported.",'
        '"follow_up_query":"rank fusion method"}]}'
    )
    agent = VerifierAgent(llm)

    result = agent(
        {
            "question": "What method?",
            "answer": "The method is reciprocal rank fusion. [9]",
            "passages": [{"citation_id": "[1]", "text": "Some evidence."}],
        }
    )

    assert result["claim_verification"][0]["status"] == "insufficient"
    assert result["claim_verification"][0]["evidence_ids"] == []
    assert result["missing_evidence_queries"] == ["rank fusion method"]


def test_verifier_without_passages_requests_original_question() -> None:
    llm = FakeLLM("")
    result = VerifierAgent(llm)(
        {
            "query": "What does the corpus show?",
            "answer": "No evidence was found.",
            "passages": [],
        }
    )

    assert result["claim_verification"][0]["status"] == "insufficient"
    assert result["missing_evidence_queries"] == ["What does the corpus show?"]
    assert llm.messages is None


def test_verifier_degrades_gracefully_when_model_output_is_not_json() -> None:
    result = VerifierAgent(FakeLLM("not JSON"))(
        {
            "query": "Question",
            "answer": "Claim.",
            "passages": [{"citation_id": "[1]", "text": "Evidence."}],
        }
    )

    assert result["claim_verification"][0]["status"] == "insufficient"
    assert result["claim_verification"][0]["evidence_ids"] == []
    assert result["missing_evidence_queries"] == ["Claim."]


def test_verifier_marks_unmatched_claims_insufficient() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"supported",'
        '"evidence_ids":["[1]"],"reason":"Directly stated."}]}'
    )
    result = VerifierAgent(llm)(
        {
            "query": "Question",
            "answer": "First claim. [1] Second claim has no result.",
            "passages": [{"citation_id": "[1]", "text": "Evidence."}],
        }
    )

    assert len(result["claim_verification"]) == 2
    assert result["claim_verification"][0]["status"] == "supported"
    assert result["claim_verification"][1]["status"] == "insufficient"
