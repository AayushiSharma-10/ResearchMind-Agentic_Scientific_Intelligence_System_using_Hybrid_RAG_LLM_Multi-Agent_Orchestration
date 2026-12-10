"""Conservative claim verification against retrieved research passages."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from researchmind.config import MAX_SUB_QUERIES
from researchmind.llm.model import LocalLLM
from researchmind.llm.prompts import format_evidence_context

LOGGER = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r"\[([^\[\]\r\n]+)\]")
_CITATION_ONLY_PATTERN = re.compile(r"(?:\[[^\[\]\r\n]+\]\s*)+")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_ALLOWED_STATUSES = {
    "supported",
    "partially_supported",
    "contradicted",
    "insufficient",
}
_VERIFIER_MAX_TOKENS = 512

_SYSTEM_PROMPT = """\
You are a conservative evidence verifier for scientific answers.
Evaluate each supplied answer claim only against the supplied evidence passages.
Do not treat the claim itself as evidence. Use only evidence citation labels that
appear in the supplied passages. Use supported only when all material parts are
directly supported. Use partially_supported when at least one material part is
supported but another is unresolved. Use contradicted only for a direct conflict;
use insufficient when no material part is supported. For partial or insufficient
claims, name the supported and unresolved parts in the reason and target the
follow-up search query at the unresolved part. Return only a JSON object with a "results" array. Each
result must contain claim_id, status, evidence_ids, reason, follow_up_query,
and contradiction_quote. For contradicted claims, contradiction_quote must be
an exact quote from a cited passage that directly conflicts with the claim;
otherwise use insufficient and an empty quote.
Keep each reason to at most 18 words and use an empty follow_up_query for
supported claims. Do not output internal reasoning. /no_think
"""


class ChatGenerator(Protocol):
    """Interface for the local chat model used by verification."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Return a model response for the supplied chat messages."""
        ...


class VerifierAgent:
    """Verify answer claims and request bounded evidence refreshes if needed."""

    def __init__(self, llm: ChatGenerator | None = None) -> None:
        self._llm = llm

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Return per-claim verification and follow-up retrieval queries."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        question = self._question(state)
        answer = state.get("answer", state.get("final_answer"))
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("state is missing a non-empty answer")
        passages = state.get("passages", [])
        if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes, bytearray)):
            raise TypeError("state passages must be a sequence")

        started = time.perf_counter()
        claims = self._claims(answer)
        if not claims:
            return self._result([], [], started)
        if not passages:
            results = [
                {
                    "claim": claim,
                    "status": "insufficient",
                    "evidence_ids": [],
                    "reason": "No retrieved evidence passages were available.",
                }
                for claim in claims
            ]
            return self._result(results, [question], started)

        messages = self._messages(question, claims, passages)
        if self._llm is None:
            self._llm = LocalLLM()
        max_tokens = _VERIFIER_MAX_TOKENS
        if isinstance(self._llm, LocalLLM):
            max_tokens = min(max_tokens, self._llm.config.n_ctx - 1)
        response = self._llm.generate(messages, max_tokens=max_tokens, temperature=0.0)
        if not isinstance(response, str):
            raise TypeError("verifier model must return a string")
        try:
            payload = self._parse_response(response)
        except ValueError as exc:
            LOGGER.warning("Verifier model returned unusable JSON: %s", exc)
            payload = {}
        known_ids = self._known_citation_ids(passages)
        passage_texts = self._citation_text_by_id(passages)
        verified, missing_queries = self._validate_results(
            claims, payload, known_ids, passage_texts
        )
        return self._result(verified, missing_queries, started)

    @staticmethod
    def _question(state: Mapping[str, Any]) -> str:
        for key in ("query", "user_query", "question"):
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())
        raise ValueError("state is missing a non-empty query")

    @staticmethod
    def _claims(answer: str) -> list[str]:
        claims: list[str] = []
        for part in _SENTENCE_BOUNDARY.split(answer):
            claim = part.strip().lstrip("-* ").strip()
            if not claim:
                continue
            if _CITATION_ONLY_PATTERN.fullmatch(claim):
                if claims:
                    claims[-1] = f"{claims[-1]} {claim}"
                continue
            claims.append(claim)
        return claims

    @staticmethod
    def _known_citation_ids(passages: Sequence[Mapping[str, Any]]) -> set[str]:
        citation_ids: set[str] = set()
        for index, passage in enumerate(passages, start=1):
            if not isinstance(passage, Mapping):
                raise TypeError(f"passage {index} must be a mapping")
            citation_ids.add(VerifierAgent._passage_citation_id(passage, index))
        return citation_ids

    @staticmethod
    def _passage_citation_id(passage: Mapping[str, Any], index: int) -> str:
        value = passage.get("citation_id")
        if isinstance(value, str) and value.strip():
            return value.strip()
        number = passage.get("citation_number")
        return f"[{number}]" if isinstance(number, int) else f"[{index}]"

    @staticmethod
    def _citation_text_by_id(passages: Sequence[Mapping[str, Any]]) -> dict[str, str]:
        texts: dict[str, str] = {}
        for index, passage in enumerate(passages, start=1):
            if not isinstance(passage, Mapping):
                raise TypeError(f"passage {index} must be a mapping")
            text = passage.get("text")
            if isinstance(text, str):
                texts[VerifierAgent._passage_citation_id(passage, index)] = text
        return texts

    @staticmethod
    def _messages(
        question: str,
        claims: Sequence[str],
        passages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, str]]:
        claim_records = [
            {
                "claim_id": f"C{index}",
                "claim": claim,
                "answer_citations": sorted(
                    f"[{match.strip()}]"
                    for match in _CITATION_PATTERN.findall(claim)
                    if match.strip()
                ),
            }
            for index, claim in enumerate(claims, start=1)
        ]
        user_content = (
            f"Question:\n{question}\n\n"
            f"Claims to verify:\n{json.dumps(claim_records, ensure_ascii=False)}\n\n"
            f"Retrieved evidence:\n{format_evidence_context(passages)}\n\n"
            "Return one result per claim using this exact JSON shape:\n"
            '{"results":[{"claim_id":"C1","status":"supported",'
            '"evidence_ids":["[1]"],"reason":"Brief support.",'
            '"follow_up_query":"","contradiction_quote":""}]}'
        )
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _parse_response(response: str) -> Mapping[str, Any]:
        cleaned = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        decoder = json.JSONDecoder()
        for index, character in enumerate(cleaned):
            if character != "{":
                continue
            try:
                payload, _ = decoder.raw_decode(cleaned[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, Mapping):
                return payload
        raise ValueError("verifier model did not return a valid JSON object")

    @staticmethod
    def _validate_results(
        claims: Sequence[str],
        payload: Mapping[str, Any],
        known_ids: set[str],
        passage_texts: Mapping[str, str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        # Small local models often return fewer (or malformed) results than
        # there are claims.  Be conservative: mark anything unusable as
        # insufficient instead of failing the whole query.
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raw_results = []

        expected_ids = {f"C{index}" for index in range(1, len(claims) + 1)}
        by_id: dict[str, Mapping[str, Any]] = {}
        for result in raw_results:
            if not isinstance(result, Mapping):
                continue
            claim_id = result.get("claim_id")
            if not isinstance(claim_id, str) or claim_id not in expected_ids or claim_id in by_id:
                continue
            by_id[claim_id] = result
        if len(by_id) != len(claims):
            LOGGER.warning(
                "Verifier returned %d usable result(s) for %d claim(s); "
                "unmatched claims will be marked insufficient",
                len(by_id),
                len(claims),
            )

        verified: list[dict[str, Any]] = []
        missing_queries: list[str] = []
        for index, claim in enumerate(claims, start=1):
            claim_id = f"C{index}"
            result = by_id.get(claim_id)
            if result is None:
                verified.append(
                    {
                        "claim": claim,
                        "status": "insufficient",
                        "evidence_ids": [],
                        "reason": "Verifier did not return a result for this claim.",
                    }
                )
                query = " ".join(claim.split())
                if query not in missing_queries:
                    missing_queries.append(query)
                continue
            status = result.get("status")
            if status not in _ALLOWED_STATUSES:
                status = "insufficient"
            reason = result.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                reason = "Verifier did not return a usable reason."
            raw_evidence_ids = result.get("evidence_ids")
            if not isinstance(raw_evidence_ids, list) or not all(
                isinstance(item, str) for item in raw_evidence_ids
            ):
                raw_evidence_ids = []

            evidence_ids = sorted({item.strip() for item in raw_evidence_ids})
            unknown_ids = set(evidence_ids) - known_ids
            answer_citations = {
                f"[{citation.strip()}]"
                for citation in _CITATION_PATTERN.findall(claim)
                if citation.strip()
            }
            unknown_answer_citations = answer_citations - known_ids
            if unknown_ids:
                LOGGER.warning(
                    "Verifier named unknown evidence IDs for claim %s: %s",
                    index,
                    sorted(unknown_ids),
                )
                evidence_ids = sorted(set(evidence_ids) & known_ids)
                status = "insufficient"
                reason = "Verifier cited unavailable evidence; support is unconfirmed."
            elif unknown_answer_citations:
                LOGGER.warning(
                    "Answer claim %s cites unavailable evidence IDs: %s",
                    index,
                    sorted(unknown_answer_citations),
                )
                status = "insufficient"
                reason = "Answer cited unavailable evidence; support is unconfirmed."
            elif status == "contradicted":
                quote = result.get("contradiction_quote")
                cited_texts = [passage_texts.get(item, "") for item in evidence_ids]
                if (
                    not isinstance(quote, str)
                    or not quote.strip()
                    or not any(quote.strip() in text for text in cited_texts)
                ):
                    status = "insufficient"
                    reason = "Verifier did not provide a matching direct-contradiction quote."
            if status in {"supported", "partially_supported"} and not evidence_ids:
                status = "insufficient"
                reason = "Verifier found no available citation supporting this claim."

            verified.append(
                {
                    "claim": claim,
                    "status": status,
                    "evidence_ids": evidence_ids,
                    "reason": reason.strip(),
                }
            )
            if status != "supported":
                query = result.get("follow_up_query")
                if not isinstance(query, str) or not query.strip():
                    query = claim
                normalized_query = " ".join(query.split())
                if normalized_query not in missing_queries:
                    missing_queries.append(normalized_query)

        return verified, missing_queries[:MAX_SUB_QUERIES]

    @staticmethod
    def _result(
        verified: list[dict[str, Any]],
        missing_queries: list[str],
        started: float,
    ) -> dict[str, Any]:
        return {
            "claim_verification": verified,
            "missing_evidence_queries": missing_queries,
            "verification_seconds": time.perf_counter() - started,
        }
