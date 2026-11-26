"""Tests for processed paper and chunk records."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import researchmind.ingestion.process as process_module
from researchmind.io_utils import read_jsonl, write_jsonl


def test_process_writes_stable_chunk_ids_and_citation_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.touch()
    metadata = {
        "arxiv_id": "arxiv-123",
        "title": "A study of retrieval",
        "authors": ["A. Author"],
        "abstract": "An abstract.",
        "categories": ["cs.IR"],
        "published": "2026-01-01",
        "updated": "2026-01-02",
        "doi": "10.1234/example",
        "abs_url": "https://example.org/paper",
        "pdf_url": "https://example.org/paper.pdf",
        "pdf_path": str(pdf_path),
    }
    write_jsonl(tmp_path / "raw" / "metadata.jsonl", [metadata])
    monkeypatch.setattr(process_module, "extract_pdf", lambda _: "one two three four five")
    monkeypatch.setattr(
        process_module,
        "PdfReader",
        lambda _: SimpleNamespace(pages=[object(), object()]),
    )

    paper_count, chunk_count = process_module.process(
        root=tmp_path, chunk_size=4, overlap=1
    )

    chunks = read_jsonl(tmp_path / "processed" / "chunks.jsonl")
    assert (paper_count, chunk_count) == (1, 2)
    assert [chunk["chunk_id"] for chunk in chunks] == [
        "arxiv-123::chunk-0000",
        "arxiv-123::chunk-0001",
    ]
    for chunk in chunks:
        assert chunk["arxiv_id"] == metadata["arxiv_id"]
        assert chunk["title"] == metadata["title"]
        assert chunk["authors"] == metadata["authors"]
        assert chunk["published"] == metadata["published"]
        assert chunk["categories"] == metadata["categories"]
        assert chunk["doi"] == metadata["doi"]
        assert chunk["abs_url"] == metadata["abs_url"]
        assert chunk["pdf_url"] == metadata["pdf_url"]
