"""Evidence-aware prompt formatting for local research question answering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SYSTEM_PROMPT = """\
You are ResearchMind, an assistant for scientific literature research.
Answer the user's question using only the supplied evidence passages.
Place the passage citation label (for example, [1]) after each supported claim.
Do not invent sources, page numbers, quotations, or findings. If the evidence is
insufficient, say so clearly and identify what could not be established.
Distinguish a paper's reported results from your own interpretation.
"""


def format_evidence_context(passages: Sequence[Mapping[str, Any]]) -> str:
    """Format retrieved passages with stable inline citation labels and metadata."""
    if isinstance(passages, (str, bytes)):
        raise TypeError("passages must be a sequence of result mappings")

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
        page = passage.get("page", passage.get("page_start"))
        if isinstance(page, int) and not isinstance(page, bool):
            page_end = passage.get("page_end")
            if isinstance(page_end, int) and not isinstance(page_end, bool) and page_end > page:
                metadata.append(f"pages: {page}-{page_end}")
            else:
                metadata.append(f"page: {page}")

        header = " | ".join(metadata)
        formatted.append(
            f"{label}{f' ({header})' if header else ''}\n{text.strip()}"
        )

    if not formatted:
        return "No retrieved evidence passages were provided."
    return "\n\n".join(formatted)


def build_evidence_messages(
    question: str, passages: Sequence[Mapping[str, Any]]
) -> list[dict[str, str]]:
    """Build chat messages that preserve source IDs beside their passage text."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    context = format_evidence_context(passages)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question:\n{question.strip()}\n\nEvidence:\n{context}",
        },
    ]