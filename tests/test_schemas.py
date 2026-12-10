"""Tests for the shared M3 chunk/evidence/citation schema contracts.

These tests verify that:
  * Legacy TypedDict shapes (Chunk, SearchResult, Evidence) remain usable.
  * New helpers (make_citation_id, build_citation_map) produce stable results.
  * Raw M1/M2 output (arxiv_id instead of paper_id) is handled gracefully.
  * Serialization round-trips work through plain dictionaries.
"""

from __future__ import annotations

import json
from typing import Any

from researchmind.schemas import (
    Chunk,
    Evidence,
    EvidencePassage,
    RetrievedChunk,
    SearchResult,
    SynthesisResult,
    build_citation_map,
    make_citation_id,
)

# ---------------------------------------------------------------------------
# Citation ID helpers
# ---------------------------------------------------------------------------


def test_make_citation_id_is_stable_and_one_based() -> None:
    assert make_citation_id(1) == "[1]"
    assert make_citation_id(12) == "[12]"


def test_build_citation_map_from_evidence_passages() -> None:
    passages: list[dict[str, Any]] = [
        {
            "citation_id": "[1]",
            "chunk_id": "paper-a::chunk-0012",
            "paper_id": "paper-a",
            "title": "Paper A",
            "authors": ["Ada Lovelace", "Alan Turing"],
            "published": "2024-01-01",
            "doi": "10.1/example",
            "page_start": 3,
            "page_end": 4,
            "section": "Methodology",
            "text": "Evidence text.",
        }
    ]

    mapping = build_citation_map(passages)

    assert set(mapping) == {"[1]"}
    entry = mapping["[1]"]
    assert entry["chunk_id"] == "paper-a::chunk-0012"
    assert entry["paper_id"] == "paper-a"
    assert entry["title"] == "Paper A"
    assert entry["authors"] == ["Ada Lovelace", "Alan Turing"]
    assert entry["page_start"] == 3
    assert entry["page_end"] == 4
    assert entry["section"] == "Methodology"


def test_build_citation_map_accepts_raw_m1_m2_arxiv_id() -> None:
    """M1 chunks and M2 results use arxiv_id, not paper_id."""
    passages: list[dict[str, Any]] = [
        {
            "chunk_id": "arxiv-123::chunk-0001",
            "arxiv_id": "arxiv-123",
            "text": "Retrieved passage.",
        },
        {
            "citation_id": "[C2]",
            "chunk_id": "arxiv-456::chunk-0002",
            "arxiv_id": "arxiv-456",
            "page": 7,
            "text": "Second passage.",
        },
    ]

    mapping = build_citation_map(passages)

    assert set(mapping) == {"[1]", "[C2]"}
    assert mapping["[1]"]["paper_id"] == "arxiv-123"
    assert mapping["[C2]"]["paper_id"] == "arxiv-456"
    # M2's flat `page` field is used as page_start when page_start is absent.
    assert mapping["[C2]"]["page_start"] == 7
    # Missing optional metadata is represented honestly, never fabricated.
    assert mapping["[1]"]["title"] is None
    assert mapping["[1]"]["authors"] == []
    assert mapping["[1]"]["doi"] is None
    assert mapping["[1]"]["page_start"] is None


def test_build_citation_map_rejects_duplicate_ids_by_last_write_wins() -> None:
    """Duplicate citation labels must collapse, not produce a second entry."""
    passages: list[dict[str, Any]] = [
        {"citation_id": "[1]", "chunk_id": "a", "text": "first"},
        {"citation_id": "[1]", "chunk_id": "b", "text": "second"},
    ]
    mapping = build_citation_map(passages)
    assert set(mapping) == {"[1]"}
    assert mapping["[1]"]["chunk_id"] == "b"


# ---------------------------------------------------------------------------
# Backwards compatibility with legacy shapes
# ---------------------------------------------------------------------------


def test_legacy_typeddict_shapes_remain_constructible() -> None:
    chunk: Chunk = {
        "chunk_id": "arxiv-1::chunk-0",
        "arxiv_id": "arxiv-1",
        "title": "A Paper",
        "authors": ["Author"],
        "published": "2025-01-01",
        "categories": ["cs.LG"],
        "chunk_index": 0,
        "text": "Content.",
    }
    retrieved: RetrievedChunk = {
        "chunk_id": "arxiv-1::chunk-0",
        "paper_id": "arxiv-1",
        "title": "A Paper",
        "page": 1,
        "section": "Intro",
        "text": "Content.",
    }
    result: SearchResult = {**retrieved, "score": 0.9, "rank": 1, "source": "bm25"}
    evidence: Evidence = {
        "chunk_id": "arxiv-1::chunk-0",
        "paper_id": "arxiv-1",
        "quote": "Content.",
    }
    passage: EvidencePassage = {
        "citation_id": "[1]",
        "chunk_id": "arxiv-1::chunk-0",
        "paper_id": "arxiv-1",
        "text": "Content.",
    }
    synthesis: SynthesisResult = {
        "answer": "Answer [1]",
        "citations": {},
        "evidence_ids": [],
        "insufficient_evidence": False,
        "warnings": [],
        "generation_status": "success",
        "synthesis_seconds": 0.1,
    }

    assert chunk["chunk_id"] == result["chunk_id"] == passage["chunk_id"]
    assert result["source"] == "bm25"
    assert evidence["quote"] == "Content."
    assert synthesis["generation_status"] == "success"


def test_schema_records_are_json_serializable() -> None:
    mapping = build_citation_map(
        [{"citation_id": "[1]", "chunk_id": "c1", "arxiv_id": "p1", "text": "t"}]
    )
    encoded = json.dumps({"mapping": mapping}, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["mapping"]["[1]"]["chunk_id"] == "c1"
