# Part 1 | Owner: Member 2 | Module: BM25 sparse retrieval
"""BM25 sparse retrieval over ResearchMind's processed text chunks."""

from __future__ import annotations

import logging
import math
import pickle
import re
from pathlib import Path
from typing import Any, Iterable

from rank_bm25 import BM25Okapi

from researchmind.io_utils import read_jsonl
from researchmind.schemas import RetrievedChunkWithCitation, SearchResult

LOGGER = logging.getLogger(__name__)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_INDEX_PATH = Path("data/indexes/bm25.pkl")
_INDEX_FORMAT_VERSION = 1

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself no
    nor not of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your yours yourself
    yourselves
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, tokenize technical terms, and remove common English stopwords."""
    return [
        token
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOPWORDS
    ]


def _optional_page(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _normalize_chunk(
    record: dict[str, Any], fallback_index: int, per_paper_counts: dict[str, int]
) -> RetrievedChunkWithCitation | None:
    text = record.get("text")
    paper_value = record.get("paper_id", record.get("arxiv_id"))
    if not isinstance(text, str) or paper_value is None:
        return None

    paper_id = str(paper_value)
    if not paper_id:
        return None

    raw_chunk_id = record.get("chunk_id")
    if raw_chunk_id is not None and str(raw_chunk_id):
        chunk_id = str(raw_chunk_id)
    else:
        raw_index = record.get("chunk_index")
        try:
            chunk_index = int(raw_index) if raw_index is not None else per_paper_counts.get(paper_id, 0)
        except (TypeError, ValueError):
            chunk_index = per_paper_counts.get(paper_id, fallback_index)
        chunk_id = f"{paper_id}::chunk-{chunk_index:04d}"

    per_paper_counts[paper_id] = per_paper_counts.get(paper_id, 0) + 1
    title = record.get("title")
    section = record.get("section")
    chunk: RetrievedChunkWithCitation = {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "title": title if isinstance(title, str) else None,
        "page": _optional_page(record.get("page")),
        "section": section if isinstance(section, str) else None,
        "text": text,
    }
    authors = record.get("authors")
    if isinstance(authors, list) and all(isinstance(author, str) for author in authors):
        chunk["authors"] = authors
    categories = record.get("categories")
    if isinstance(categories, list) and all(
        isinstance(category, str) for category in categories
    ):
        chunk["categories"] = categories
    published = record.get("published")
    if isinstance(published, str):
        chunk["published"] = published
    abs_url = record.get("abs_url")
    if isinstance(abs_url, str):
        chunk["abs_url"] = abs_url
    pdf_url = record.get("pdf_url")
    if isinstance(pdf_url, str):
        chunk["pdf_url"] = pdf_url
    doi = record.get("doi")
    if doi is None or isinstance(doi, str):
        if "doi" in record:
            chunk["doi"] = doi
    raw_chunk_index = record.get("chunk_index")
    if isinstance(raw_chunk_index, int) and not isinstance(raw_chunk_index, bool):
        chunk["chunk_index"] = raw_chunk_index
    page_start = _optional_page(record.get("page_start"))
    if page_start is not None:
        chunk["page_start"] = page_start
    page_end = _optional_page(record.get("page_end"))
    if page_end is not None:
        chunk["page_end"] = page_end
    return chunk


def load_chunks(processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> list[Chunk]:
    """Load chunk records from JSONL files, normalizing ingestion metadata."""
    directory = Path(processed_dir)
    if not directory.is_dir():
        LOGGER.warning("Processed data directory does not exist: %s", directory)
        return []

    chunks: list[RetrievedChunkWithCitation] = []
    per_paper_counts: dict[str, int] = {}
    for path in sorted(directory.glob("*.jsonl")):
        if path.name.casefold() == "papers.jsonl":
            continue
        for row_number, record in enumerate(read_jsonl(path)):
            chunk = _normalize_chunk(record, row_number, per_paper_counts)
            if chunk is None:
                LOGGER.warning(
                    "Skipping invalid chunk record %s:%d (requires paper ID and string text)",
                    path,
                    row_number + 1,
                )
                continue
            chunks.append(chunk)

    LOGGER.info("Loaded %d chunks from %s", len(chunks), directory)
    return chunks


class BM25Retriever:
    """Build, persist, and query a BM25Okapi index over text chunks."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        index_path: str | Path = DEFAULT_INDEX_PATH,
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be a finite positive number")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self.index_path = Path(index_path)
        self.chunks: list[RetrievedChunkWithCitation] = []
        self._tokenized_corpus: list[list[str]] = []
        self._index: BM25Okapi | None = None

    def build(self, chunks: Iterable[dict[str, Any]]) -> None:
        """Create an in-memory BM25 index from normalized or ingestion-format chunks."""
        self.chunks = []
        self._tokenized_corpus = []
        per_paper_counts: dict[str, int] = {}

        for index, record in enumerate(chunks):
            normalized = _normalize_chunk(record, index, per_paper_counts)
            if normalized is None:
                LOGGER.warning(
                    "Skipping invalid chunk at position %d (requires paper ID and string text)",
                    index,
                )
                continue
            self.chunks.append(normalized)
            self._tokenized_corpus.append(tokenize(normalized["text"]))

        if not self._tokenized_corpus or not any(self._tokenized_corpus):
            self._index = None
        else:
            self._index = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)
        LOGGER.info("Built BM25 index for %d chunks", len(self.chunks))

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        """Return up to k positively-scored chunks in descending BM25 order."""
        if k <= 0 or self._index is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )
        positive_indices = [
            index
            for index in ranked_indices
            if math.isfinite(float(scores[index])) and float(scores[index]) > 0
        ][:k]

        return [
            {
                **self.chunks[index],
                "score": float(scores[index]),
                "rank": rank,
                "source": "bm25",
            }
            for rank, index in enumerate(positive_indices, start=1)
        ]

    def save(self, path: str | Path | None = None) -> Path:
        """Persist the chunks and BM25 settings to a local pickle file."""
        target = Path(path) if path is not None else self.index_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _INDEX_FORMAT_VERSION,
            "k1": self.k1,
            "b": self.b,
            "chunks": self.chunks,
        }
        with target.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.index_path = target
        LOGGER.info("Saved BM25 index to %s", target)
        return target

    def load(self, path: str | Path | None = None) -> BM25Retriever:
        """Load a persisted index into this retriever and return it."""
        target = Path(path) if path is not None else self.index_path
        with target.open("rb") as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, dict) or payload.get("format_version") != _INDEX_FORMAT_VERSION:
            raise ValueError(f"Unsupported or invalid BM25 index format: {target}")
        chunks = payload.get("chunks")
        if not isinstance(chunks, list):
            raise ValueError(f"Invalid BM25 index chunks: {target}")

        self.k1 = float(payload["k1"])
        self.b = float(payload["b"])
        self.index_path = target
        self.build(chunks)
        LOGGER.info("Loaded BM25 index from %s", target)
        return self


if __name__ == "__main__":
    retriever = BM25Retriever()
    retriever.build(load_chunks())
    retriever.save()
    for result in retriever.search("BM25 retrieval augmented generation", k=5):
        print(result)
