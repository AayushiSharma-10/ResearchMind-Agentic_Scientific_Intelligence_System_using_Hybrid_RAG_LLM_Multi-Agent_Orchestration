"""Evidence-aware prompt formatting for local research question answering.

M3 additions (2025):
  - Richer SYSTEM_PROMPT with explicit grounding and citation instructions.
  - Specialized prompt templates: summarization, methodology, datasets,
    experimental results, comparative review, limitations, research gaps.
  - Token budget enforcement: estimate_tokens(), trim_passages_to_budget().
  - Prompt template registry: get_prompt_template().
  - All additions are backwards-compatible.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt (unchanged public constant)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are ResearchMind, an assistant for scientific literature research.
Answer the user's question using only the supplied evidence passages.
Place the passage citation label (for example, [1]) after each supported claim.
Do not invent sources, page numbers, quotations, or findings. If the evidence is
insufficient, say so clearly and identify what could not be established.
Distinguish a paper's reported results from your own interpretation.
"""

# ---------------------------------------------------------------------------
# Specialized prompt templates (M3 additions)
# ---------------------------------------------------------------------------

_SUMMARIZATION_SYSTEM = """\
You are ResearchMind, a scientific literature assistant.
Summarize the supplied research papers using only the evidence passages provided.
For each distinct paper, provide: title (as stated in evidence), main objective,
key methodology, primary results, and stated limitations.
Use citation labels (e.g. [1]) after every paper-specific claim.
Do not fabricate authors, datasets, numbers, or findings not present in the evidence.
If a field is not mentioned in the evidence, write "Not reported in retrieved evidence."
"""

_METHODOLOGY_SYSTEM = """\
You are ResearchMind, a scientific literature assistant specializing in research methods.
Explain the methodologies described in the supplied evidence passages.
For each methodology: describe the approach, datasets used, evaluation metrics,
and key design choices, using citation labels (e.g. [1]) after every specific claim.
Do not invent technical details absent from the evidence.
If the methodology is incompletely described in the evidence, say so explicitly.
"""

_DATASET_SYSTEM = """\
You are ResearchMind, a scientific literature assistant.
List every dataset and every model or architecture that the supplied evidence
passages name. Use one short bullet per dataset and one per model, and end each
bullet with its citation label (for example, [1]).
Name the dataset or model exactly as the evidence states it.
Add details such as size, domain, or preprocessing only when the evidence states
them; otherwise leave those details out instead of writing a placeholder.
If a dataset or model name appears in the evidence, never answer
"Not reported in retrieved evidence" for it.
"""

_RESULTS_SYSTEM = """\
You are ResearchMind, a scientific literature assistant.
Report the experimental results described in the supplied evidence passages.
For each result: reproduce the exact numbers as stated, the evaluation metric, the
experimental conditions, and the comparison baseline where available.
Use citation labels (e.g. [1]) for every numerical claim.
Never paraphrase numbers in ways that change their magnitude or meaning.
Write "Not reported in retrieved evidence" for missing fields.
"""

_COMPARATIVE_SYSTEM = """\
You are ResearchMind, a scientific literature assistant specializing in comparative analysis.
Compare the papers described in the supplied evidence across these dimensions:
research objective, methodology, datasets, evaluation metrics, reported results,
and stated limitations.
Produce a structured comparison. Use citation labels (e.g. [1]) for every paper-specific claim.
If a dimension is not covered for a paper, write "Not reported in retrieved evidence."
Do not infer or generalize beyond what the evidence states.
"""

_LIMITATIONS_SYSTEM = """\
You are ResearchMind, a scientific literature assistant.
Analyze the limitations reported in the supplied evidence passages.
Distinguish:
1. EXPLICITLY STATED LIMITATIONS: limitations the authors acknowledge directly.
2. REPORTED CONSTRAINTS: scope, dataset, or compute restrictions mentioned by the authors.
Do not infer limitations that the authors did not state.
Use citation labels (e.g. [1]) for every specific limitation claim.
"""

_GAPS_SYSTEM = """\
You are ResearchMind, a scientific literature assistant.
Analyze research gaps based on the supplied evidence passages.
Distinguish clearly between:
1. EXPLICIT RESEARCH GAPS: gaps directly identified by the paper authors.
2. REPORTED LIMITATIONS: constraints the authors acknowledge.
3. INFERRED OPPORTUNITIES: potential directions you observe by comparing the papers.

Label each category explicitly. Use citation labels (e.g. [1]) for claims grounded
in the evidence. For inferred opportunities, state clearly that these are your
observations, not claims made by the authors.
"""

_TEMPLATE_MAP: dict[str, str] = {
    "qa": SYSTEM_PROMPT,
    "summarization": _SUMMARIZATION_SYSTEM,
    "methodology": _METHODOLOGY_SYSTEM,
    "dataset": _DATASET_SYSTEM,
    "results": _RESULTS_SYSTEM,
    "comparative": _COMPARATIVE_SYSTEM,
    "limitations": _LIMITATIONS_SYSTEM,
    "gaps": _GAPS_SYSTEM,
}


# Concise answers keep claim verification fast: every bullet becomes a claim
# that the verifier must check with a second model pass.
CONCISENESS_INSTRUCTION = (
    "Keep the answer concise: at most five short bullet points, one claim per "
    "bullet, with the citation label after each bullet. Do not restate the question. "
    "Return only the final answer, not internal reasoning. /no_think"
)


def get_prompt_template(task: str) -> str:
    """Return the system prompt for the given task type.

    Supported tasks: qa, summarization, methodology, dataset, results,
    comparative, limitations, gaps.  Falls back to the default QA prompt
    for unknown task types with a warning.
    """
    template = _TEMPLATE_MAP.get(task)
    if template is None:
        LOGGER.warning("Unknown prompt task %r; falling back to default QA prompt", task)
        return SYSTEM_PROMPT
    return template


# ---------------------------------------------------------------------------
# Token budget utilities (conservative character-based fallback)
# ---------------------------------------------------------------------------

# A conservative ratio: 1 token ≈ 4 characters for English scientific text.
_CHARS_PER_TOKEN: float = 4.0

# Evidence passages from PDF chunks are usually 4,000-8,000 characters long.
# Feeding several of them verbatim makes CPU-only inference take many minutes,
# because prompt processing dominates the runtime.  Keeping the head of each
# passage preserves the reported facts while shrinking the prompt by ~4x.
# Override with RESEARCHMIND_MAX_PASSAGE_CHARS when more context is needed.
DEFAULT_MAX_PASSAGE_CHARS: int = 1500
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def max_passage_chars() -> int:
    """Return the per-passage character cap for evidence formatting."""
    raw_value = os.environ.get("RESEARCHMIND_MAX_PASSAGE_CHARS")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_MAX_PASSAGE_CHARS
    try:
        value = int(raw_value)
    except ValueError:
        LOGGER.warning("Ignoring invalid RESEARCHMIND_MAX_PASSAGE_CHARS=%r", raw_value)
        return DEFAULT_MAX_PASSAGE_CHARS
    if value < 200:
        LOGGER.warning(
            "RESEARCHMIND_MAX_PASSAGE_CHARS=%d is too small; using %d",
            value,
            DEFAULT_MAX_PASSAGE_CHARS,
        )
        return DEFAULT_MAX_PASSAGE_CHARS
    return value


_QUESTION_TERM = re.compile(r"[a-z0-9][a-z0-9\-]{2,}")
_QUESTION_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "what",
    "which",
    "were",
    "was",
    "does",
    "did",
    "how",
    "why",
    "when",
    "where",
    "are",
    "into",
    "their",
    "there",
    "about",
    "used",
    "using",
    "use",
    "paper",
    "paper's",
    "article",
    "study",
    "reported",
}


def _question_terms(question: str) -> list[str]:
    terms: list[str] = []
    for term in _QUESTION_TERM.findall(question.lower()):
        if term not in _QUESTION_STOPWORDS and term not in terms:
            terms.append(term)
    return terms


def _focused_excerpt(text: str, limit: int, question: str) -> str | None:
    """Return the sentence window of *text* that best matches the question."""
    terms = _question_terms(question)
    if not terms:
        return None

    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))

    def score(span: tuple[int, int]) -> tuple[int, int]:
        lowered = text[span[0] : span[1]].lower()
        distinct = sum(1 for term in terms if term in lowered)
        total = sum(lowered.count(term) for term in terms)
        return distinct, total

    scores = [score(span) for span in spans]
    best_score = max(scores)
    if best_score == (0, 0):
        return None
    best = scores.index(best_score)

    lower, upper = spans[best]
    index = best + 1
    while index < len(spans) and spans[index][1] - lower <= limit:
        upper = spans[index][1]
        index += 1
    index = best - 1
    while index >= 0 and upper - spans[index][0] <= limit:
        lower = spans[index][0]
        index -= 1

    excerpt = text[lower:upper].strip()
    prefix = "[...] " if lower > 0 else ""
    suffix = " [...]" if upper < len(text) else ""
    return f"{prefix}{excerpt}{suffix}"


def _clip_passage_text(text: str, limit: int, question: str = "") -> str:
    """Keep the most informative part of *text* within *limit* characters."""
    if len(text) <= limit:
        return text
    if question:
        focused = _focused_excerpt(text, limit, question)
        if focused is not None:
            return focused
    clipped = text[:limit]
    boundary = clipped.rfind(" ")
    if boundary > limit - 200:
        clipped = clipped[:boundary]
    omitted = len(text) - len(clipped)
    return f"{clipped} [... {omitted} characters omitted for length]"


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in *text* using a conservative character ratio.

    This is a heuristic (1 token ≈ 4 chars) and intentionally over-estimates
    to avoid context-window overflows.  It is not suitable for exact accounting
    but is sufficient for budget decisions.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return max(1, int(len(text) / _CHARS_PER_TOKEN) + 1)


def trim_passages_to_budget(
    passages: Sequence[Mapping[str, Any]],
    *,
    token_budget: int,
    system_prompt: str = SYSTEM_PROMPT,
    question: str = "",
) -> tuple[list[Mapping[str, Any]], list[str]]:
    """Trim *passages* so the total prompt stays within *token_budget* tokens.

    Returns (kept_passages, omitted_warnings).

    Passages are ordered by their position in the input list (highest-scoring
    passages should come first).  Lower-ranked passages are removed first.

    Each passage is first reduced to at most
    ``RESEARCHMIND_MAX_PASSAGE_CHARS`` characters (keeping the excerpt that
    best matches *question*) and the budget is then computed on that excerpt.
    Clipping before accounting is what lets several relevant passages fit
    instead of one whole multi-thousand-character chunk, without growing the
    prompt.

    The budget accounts for:
      - System prompt tokens.
      - Question tokens.
      - Per-passage formatted text tokens.
      - A conservative 256-token overhead for chat scaffolding.
    """
    if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes)):
        raise TypeError("passages must be a sequence")
    if not isinstance(token_budget, int) or token_budget <= 0:
        raise ValueError("token_budget must be a positive integer")

    overhead = 256
    used = estimate_tokens(system_prompt) + estimate_tokens(question) + overhead
    char_limit = max_passage_chars()

    kept: list[Mapping[str, Any]] = []
    omitted: list[str] = []

    for passage in passages:
        if not isinstance(passage, Mapping):
            continue
        text = passage.get("text", "")
        if not isinstance(text, str):
            continue
        if len(text) > char_limit:
            excerpt = _clip_passage_text(text, char_limit, question)
            passage = {**passage, "text": excerpt}
            text = excerpt
        passage_tokens = estimate_tokens(text) + 50  # metadata overhead
        if used + passage_tokens <= token_budget:
            kept.append(passage)
            used += passage_tokens
        else:
            cid = passage.get("citation_id", passage.get("chunk_id", "unknown"))
            omitted.append(f"Passage {cid} was omitted due to context-window budget constraints.")

    return kept, omitted


# ---------------------------------------------------------------------------
# Evidence-context formatter (unchanged public API + richer output)
# ---------------------------------------------------------------------------


def format_evidence_context(
    passages: Sequence[Mapping[str, Any]],
    *,
    question: str = "",
) -> str:
    """Format retrieved passages with stable inline citation labels and metadata.

    When *question* is supplied, overlong passages keep the excerpt that best
    matches the question instead of only their opening text.
    """
    if isinstance(passages, (str, bytes)):
        raise TypeError("passages must be a sequence of result mappings")

    char_limit = max_passage_chars()
    formatted: list[str] = []
    for index, passage in enumerate(passages, start=1):
        if not isinstance(passage, Mapping):
            raise TypeError(f"passage {index} must be a mapping")
        text = passage.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"passage {index} must contain non-empty text")

        raw_label = passage.get("citation_id")
        if isinstance(raw_label, str) and raw_label.strip():
            label = raw_label.strip()
        else:
            raw_number = passage.get("citation_number")
            label = f"[{raw_number}]" if isinstance(raw_number, int) else f"[{index}]"

        metadata: list[str] = []
        paper_id = passage.get("arxiv_id", passage.get("paper_id"))
        if isinstance(paper_id, str) and paper_id:
            metadata.append(f"paper: {paper_id}")
        chunk_id = passage.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id:
            metadata.append(f"chunk: {chunk_id}")
        title = passage.get("title")
        if isinstance(title, str) and title:
            metadata.append(f"title: {title}")
        authors = passage.get("authors")
        if isinstance(authors, list) and authors:
            author_str = ", ".join(str(a) for a in authors[:3])
            if len(authors) > 3:
                author_str += " et al."
            metadata.append(f"authors: {author_str}")
        section = passage.get("section")
        if isinstance(section, str) and section:
            metadata.append(f"section: {section}")
        page = passage.get("page", passage.get("page_start"))
        if isinstance(page, int) and not isinstance(page, bool):
            page_end = passage.get("page_end")
            if isinstance(page_end, int) and not isinstance(page_end, bool) and page_end > page:
                metadata.append(f"pages: {page}-{page_end}")
            else:
                metadata.append(f"page: {page}")
        score = passage.get("score", passage.get("retrieval_score"))
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            metadata.append(f"score: {score:.3f}")

        header = " | ".join(metadata)
        clipped = _clip_passage_text(text.strip(), char_limit, question)
        formatted.append(f"{label}{f' ({header})' if header else ''}\n{clipped}")

    if not formatted:
        return "No retrieved evidence passages were provided."
    return "\n\n".join(formatted)


# ---------------------------------------------------------------------------
# Message builder (unchanged public API)
# ---------------------------------------------------------------------------


def build_evidence_messages(
    question: str,
    passages: Sequence[Mapping[str, Any]],
    *,
    task: str = "qa",
    token_budget: int | None = None,
) -> list[dict[str, str]]:
    """Build chat messages that preserve source IDs beside their passage text.

    Args:
        question: The user's research question (non-empty).
        passages: Retrieved evidence passages (may be empty).
        task: Prompt template to use (default: "qa").  See get_prompt_template().
        token_budget: If set, passages exceeding the budget are trimmed and
            a warning is appended to the user message.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    system_prompt = get_prompt_template(task)
    system_prompt = f"{system_prompt.rstrip()}\n{CONCISENESS_INSTRUCTION}"
    trimmed_passages = passages
    budget_warnings: list[str] = []

    if token_budget is not None:
        trimmed_passages, budget_warnings = trim_passages_to_budget(
            passages,
            token_budget=token_budget,
            system_prompt=system_prompt,
            question=question,
        )

    context = format_evidence_context(trimmed_passages, question=question)

    user_parts = [f"Question:\n{question.strip()}\n\nEvidence:\n{context}"]
    if budget_warnings:
        user_parts.append(
            "\nNote: The following passages were omitted due to context limits:\n"
            + "\n".join(budget_warnings)
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(user_parts)},
    ]
