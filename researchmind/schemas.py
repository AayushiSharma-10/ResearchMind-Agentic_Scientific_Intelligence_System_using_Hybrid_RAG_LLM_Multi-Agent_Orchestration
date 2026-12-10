"""Shared JSON record shapes for ingestion, retrieval, and grounded evidence.

M3 additions (2025):
  - EvidencePassage: structured evidence used by synthesis and verification,
    with stable citation_id, retrieval/reranker scores, and full source metadata.
  - CitationMapping: maps citation labels to their source chunk and paper.
  - SynthesisResult: structured output of the synthesis node.
  - Helper functions: make_citation_id, build_citation_map.

All additions are backwards-compatible.  Existing TypedDict classes (Chunk,
SearchResult, Evidence, etc.) are preserved unchanged.
"""

from __future__ import annotations

from typing import Any, TypedDict

# ---------------------------------------------------------------------------
# M1 ingestion schemas (unchanged)
# ---------------------------------------------------------------------------


class PaperMetadata(TypedDict):
    """Source metadata collected for an arXiv paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: str
    updated: str
    doi: str | None
    abs_url: str
    pdf_url: str
    pdf_path: str


class ProcessedPaper(PaperMetadata):
    """Paper metadata augmented with extracted PDF content."""

    text: str
    page_count: int


class Chunk(TypedDict):
    """Chunk record currently written to processed/chunks.jsonl."""

    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    published: str
    categories: list[str]
    chunk_index: int
    text: str


class ChunkWithCitation(Chunk, total=False):
    """Optional citation and location fields for a chunk."""

    doi: str | None
    abs_url: str
    pdf_url: str
    page_start: int
    page_end: int
    section: str


# ---------------------------------------------------------------------------
# M2 retrieval schemas (unchanged)
# ---------------------------------------------------------------------------


class RetrievedChunk(TypedDict):
    """Chunk shape after BM25 normalizes its paper identifier."""

    chunk_id: str
    paper_id: str
    title: str | None
    page: int | None
    section: str | None
    text: str


class RetrievedChunkWithCitation(RetrievedChunk, total=False):
    """Citation fields preserved when present in the input chunk."""

    authors: list[str]
    published: str
    categories: list[str]
    chunk_index: int
    doi: str | None
    abs_url: str
    pdf_url: str
    page_start: int
    page_end: int


class SearchResult(RetrievedChunkWithCitation):
    """BM25 search result with ranking information."""

    score: float
    rank: int
    source: str


# ---------------------------------------------------------------------------
# Legacy evidence schemas (unchanged)
# ---------------------------------------------------------------------------


class Evidence(TypedDict):
    """A quoted passage linked to the chunk it came from."""

    chunk_id: str
    paper_id: str
    quote: str


class CitedEvidence(Evidence, total=False):
    """Optional source details to render a human-readable citation."""

    title: str
    authors: list[str]
    published: str
    doi: str | None
    abs_url: str
    pdf_url: str
    page: int
    section: str


# ---------------------------------------------------------------------------
# M3 — structured evidence passage consumed by synthesis and verification
# ---------------------------------------------------------------------------


class EvidencePassage(TypedDict, total=False):
    """Fully structured evidence passage with stable citation label.

    Required fields: citation_id, chunk_id, paper_id, text.
    All other fields are optional and may be absent for uploaded documents.
    """

    # Required
    citation_id: str  # e.g. "[1]", "[C1]" — stable within one response
    chunk_id: str  # e.g. "arxiv-123::chunk-0012"
    paper_id: str  # arxiv_id or "upload:<hash>" for uploaded PDFs
    text: str  # the actual retrieved passage

    # Source paper metadata (may be absent for ad-hoc uploads)
    title: str | None
    authors: list[str]
    published: str  # ISO date string from arXiv
    doi: str | None
    abs_url: str
    pdf_url: str

    # Structural location
    section: str | None
    page_start: int | None
    page_end: int | None
    chunk_index: int

    # Retrieval quality signals
    retrieval_score: float
    reranker_score: float | None
    retrieval_source: str  # "bm25", "dense", "hybrid", "uploads"


class CitationMapping(TypedDict):
    """Maps a stable citation label to its source chunk and paper."""

    citation_id: str  # e.g. "[1]"
    chunk_id: str
    paper_id: str  # arxiv_id
    title: str | None
    authors: list[str]
    published: str
    doi: str | None
    page_start: int | None
    page_end: int | None
    section: str | None


class SynthesisResult(TypedDict, total=False):
    """Structured output returned by SynthesisAgent to the LangGraph state."""

    answer: str  # generated answer text with inline citations
    citations: dict[str, dict[str, Any]]  # citation_id -> {chunk_id, paper_id, ...}
    evidence_ids: list[str]  # chunk_ids of all consumed passages
    insufficient_evidence: bool  # True when no usable passages were provided
    warnings: list[str]  # non-fatal issues (omitted passages, etc.)
    generation_status: str  # "success", "no_evidence", "empty_output"
    synthesis_seconds: float


# ---------------------------------------------------------------------------
# M3 helper utilities
# ---------------------------------------------------------------------------


def make_citation_id(index: int) -> str:
    """Return the canonical citation label for position *index* (1-based)."""
    return f"[{index}]"


def build_citation_map(
    passages: list[dict[str, Any]],
) -> dict[str, CitationMapping]:
    """Build a citation_id → CitationMapping dict from a list of passages.

    Accepts both EvidencePassage dicts and raw retriever dicts (which use
    ``arxiv_id`` rather than ``paper_id``).  Missing optional fields are
    represented as *None* or empty lists — never fabricated.
    """
    mapping: dict[str, CitationMapping] = {}
    for index, passage in enumerate(passages, start=1):
        citation_id = str(passage.get("citation_id") or make_citation_id(index))
        paper_id = str(passage.get("paper_id") or passage.get("arxiv_id") or "")
        chunk_id = str(passage.get("chunk_id") or "")
        title_raw = passage.get("title")
        title: str | None = str(title_raw) if isinstance(title_raw, str) else None
        authors_raw = passage.get("authors")
        authors: list[str] = list(authors_raw) if isinstance(authors_raw, list) else []
        published = str(passage.get("published") or "")
        doi_raw = passage.get("doi")
        doi: str | None = str(doi_raw) if isinstance(doi_raw, str) else None
        page_start_raw = passage.get("page_start", passage.get("page"))
        page_start: int | None = (
            int(page_start_raw)
            if isinstance(page_start_raw, int) and not isinstance(page_start_raw, bool)
            else None
        )
        page_end_raw = passage.get("page_end")
        page_end: int | None = (
            int(page_end_raw)
            if isinstance(page_end_raw, int) and not isinstance(page_end_raw, bool)
            else None
        )
        section_raw = passage.get("section")
        section: str | None = str(section_raw) if isinstance(section_raw, str) else None

        mapping[citation_id] = CitationMapping(
            citation_id=citation_id,
            chunk_id=chunk_id,
            paper_id=paper_id,
            title=title,
            authors=authors,
            published=published,
            doi=doi,
            page_start=page_start,
            page_end=page_end,
            section=section,
        )
    return mapping
