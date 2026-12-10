"""Tests for local-model claim verification and retrieval feedback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from researchmind.agents.verifier_agent import VerifierAgent


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[dict[str, str]] | None = None
        self.max_tokens: int | None = None

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        self.messages = [dict(message) for message in messages]
        self.max_tokens = max_tokens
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
    assert llm.max_tokens == 512
    assert "/no_think" in llm.messages[0]["content"]


def test_verifier_marks_partial_support_and_requests_the_missing_detail() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"partially_supported",'
        '"evidence_ids":["[1]"],'
        '"reason":"The method is stated, but its performance impact is not reported.",'
        '"follow_up_query":"performance impact","contradiction_quote":""}]}'
    )
    result = VerifierAgent(llm)(
        {
            "query": "What method was used and how did it affect performance?",
            "answer": "The study used reciprocal rank fusion, which improved performance [1].",
            "passages": [
                {
                    "citation_id": "[1]",
                    "text": "The study used reciprocal rank fusion.",
                }
            ],
        }
    )

    assert result["claim_verification"][0]["status"] == "partially_supported"
    assert result["claim_verification"][0]["evidence_ids"] == ["[1]"]
    assert result["missing_evidence_queries"] == ["performance impact"]
    assert llm.messages is not None
    assert "partially_supported" in llm.messages[0]["content"]


def test_verifier_downgrades_partial_support_without_known_evidence() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"partially_supported",'
        '"evidence_ids":[],"reason":"No passage supports any part.",'
        '"follow_up_query":"method details","contradiction_quote":""}]}'
    )
    result = VerifierAgent(llm)(
        {
            "query": "What method was used?",
            "answer": "The study used reciprocal rank fusion.",
            "passages": [{"citation_id": "[1]", "text": "A study passage."}],
        }
    )

    assert result["claim_verification"][0]["status"] == "insufficient"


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


def test_verifier_downgrades_answer_claim_with_unavailable_citation() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"supported",'
        '"evidence_ids":["[1]"],"reason":"Supported.",'
        '"follow_up_query":""}]}'
    )
    result = VerifierAgent(llm)(
        {
            "question": "What method?",
            "answer": "The method is reciprocal rank fusion. [9]",
            "passages": [{"citation_id": "[1]", "text": "Some evidence."}],
        }
    )

    assert result["claim_verification"][0]["status"] == "insufficient"
    assert result["claim_verification"][0]["evidence_ids"] == ["[1]"]
    assert "unavailable evidence" in result["claim_verification"][0]["reason"]


def test_verifier_requires_a_matching_quote_for_contradicted_claims() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"contradicted",'
        '"evidence_ids":["[1]"],"reason":"The passage states a different method.",'
        '"follow_up_query":"","contradiction_quote":"The method uses BM25."}]}'
    )
    result = VerifierAgent(llm)(
        {
            "query": "Which method is used?",
            "answer": "The method uses dense vectors. [1]",
            "passages": [
                {"citation_id": "[1]", "text": "The method uses BM25."},
            ],
        }
    )

    assert result["claim_verification"][0]["status"] == "contradicted"


def test_verifier_downgrades_contradiction_without_a_matching_quote() -> None:
    llm = FakeLLM(
        '{"results":[{"claim_id":"C1","status":"contradicted",'
        '"evidence_ids":["[1]"],"reason":"The evidence does not mention this.",'
        '"follow_up_query":"","contradiction_quote":""}]}'
    )
    result = VerifierAgent(llm)(
        {
            "query": "Which method is used?",
            "answer": "The method uses dense vectors. [1]",
            "passages": [
                {"citation_id": "[1]", "text": "The method uses BM25."},
            ],
        }
    )

    assert result["claim_verification"][0]["status"] == "insufficient"
    assert "direct-contradiction quote" in result["claim_verification"][0]["reason"]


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
