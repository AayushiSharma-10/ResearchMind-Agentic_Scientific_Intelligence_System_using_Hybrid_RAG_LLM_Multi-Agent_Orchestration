"""Shared JSON record shapes for ingestion, retrieval, and grounded evidence."""

from __future__ import annotations

from typing import TypedDict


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
