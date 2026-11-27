# Part 4 | Owner: Member 2 | Module: API models
"""Pydantic request and response models for the local ResearchMind API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, constr

QuestionText = constr(strip_whitespace=True, min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    """Validated request for the local retrieval-and-answer workflow."""

    question: QuestionText
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"


class EvidenceResponse(BaseModel):
    """Evidence passage with the identifiers needed for inline citations."""

    citation_id: str
    arxiv_id: str
    chunk_id: str | None = None
    page: int | None = None
    section: str | None = None
    text: str
    score: float


class StageTimings(BaseModel):
    """Per-stage latency values in seconds."""

    planning: float = 0.0
    retrieval: float = 0.0
    rerank: float = 0.0
    synthesis: float = 0.0
    verification: float = 0.0
    total: float = 0.0


class QueryResponse(BaseModel):
    """Stable response shape for the Streamlit client."""

    answer: str
    evidence: list[EvidenceResponse] = Field(default_factory=list)
    claim_verification: list[dict[str, Any]] | None = None
    retrieval_rounds: int = 1
    timings: StageTimings = Field(default_factory=StageTimings)


class UploadAcceptedResponse(BaseModel):
    """Acknowledgement for a queued background upload job."""

    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    file_count: int


class UploadStatusResponse(BaseModel):
    """Current state of an in-memory upload and indexing job."""

    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    files: list[str] = Field(default_factory=list)
    chunks_indexed: int = 0
    error: str | None = None


class IndexCounts(BaseModel):
    """Chunk counts for the main and upload-only indexes."""

    bm25: int = 0
    faiss: int = 0
    uploads: int = 0


class HealthResponse(BaseModel):
    """Service and model readiness information."""

    status: Literal["ok"] = "ok"
    models_loaded: bool
    indexes: IndexCounts
    embedding_device: str | None = None
    reranker_device: str | None = None
