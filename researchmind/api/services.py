# Part 4 | Owner: Member 2 | Module: API services
"""Local workflow, PDF processing, upload indexes, and in-memory job state."""

from __future__ import annotations

import hashlib
import importlib
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from researchmind.config import (
    BM25_INDEX_PATH,
    FAISS_INDEX_PATH,
    GGUF_MODEL_PATH,
    MAX_UPLOAD_BYTES,
    UPLOAD_DIR,
)
from researchmind.retrieval.bm25 import BM25Retriever
from researchmind.retrieval.faiss_store import FaissRetriever

LOGGER = logging.getLogger(__name__)


class Pipeline(Protocol):
    """Callable interface expected from the LangGraph workflow."""

    def run_pipeline(self, question: str, options: dict[str, Any]) -> Mapping[str, Any]:
        """Run the graph and return its final state."""
        ...


class PipelineUnavailableError(RuntimeError):
    """Raised when the graph or its local models are not ready."""


class MockPipeline:
    """Deterministic pipeline for API tests and local contract demonstrations."""

    models_loaded = True

    def run_pipeline(self, question: str, options: dict[str, Any]) -> Mapping[str, Any]:
        """Return a schema-valid mock response without loading a model."""
        return {
            "answer": f"Mock answer for: {question}",
            "evidence": [],
            "claim_verification": [],
            "retrieval_rounds": 1,
            "timings": {
                "planning": 0.0,
                "retrieval": 0.0,
                "rerank": 0.0,
                "synthesis": 0.0,
                "verification": 0.0,
                "total": 0.0,
            },
        }


@dataclass
class UploadJob:
    """Mutable in-memory upload-job record."""

    job_id: str
    status: str
    files: list[str]
    chunks_indexed: int = 0
    error: str | None = None


class UploadIndexManager:
    """Keep uploaded documents in small per-job indexes, separate from corpus."""

    def __init__(self, embedder: Any | None = None) -> None:
        self.embedder = embedder
        self._segments: dict[str, tuple[BM25Retriever, FaissRetriever, list[dict[str, Any]]]] = {}
        self._lock = threading.RLock()
        self._build_lock = threading.Lock()

    def add_upload(self, job_id: str, chunks: list[dict[str, Any]]) -> int:
        """Build only the new-upload BM25 and FAISS shard, then publish it."""
        if not chunks:
            raise ValueError("The PDF contained no text chunks to index")

        with self._build_lock:
            bm25 = BM25Retriever()
            bm25.build(chunks)
            if self.embedder is None:
                from researchmind.retrieval.embeddings import Embedder

                self.embedder = Embedder()
            dense = FaissRetriever(embedder=self.embedder)
            dense.build(chunks)

            with self._lock:
                self._segments[job_id] = (
                    bm25,
                    dense,
                    [dict(chunk) for chunk in chunks],
                )
        LOGGER.info("Indexed %d uploaded chunks for job %s", len(chunks), job_id)
        return len(chunks)

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return hybrid-ranked upload evidence using both per-job indexes."""
        return self.search(query, k, mode="hybrid")

    def search(
        self, query: str, k: int, mode: str = "hybrid"
    ) -> list[dict[str, Any]]:
        """Search upload shards in the requested mode and fuse by reciprocal rank."""
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"Unsupported upload retrieval mode: {mode}")
        fused: dict[str, dict[str, Any]] = {}
        with self._lock:
            segments = list(self._segments.values())

        for bm25, dense, chunks in segments:
            originals = {str(chunk["chunk_id"]): chunk for chunk in chunks}
            retrievers = (
                (bm25,)
                if mode == "bm25"
                else (dense,)
                if mode == "dense"
                else (bm25, dense)
            )
            for retriever in retrievers:
                for result in retriever.search(query, k=k):
                    chunk_id = str(result.get("chunk_id", ""))
                    original = originals.get(chunk_id)
                    if original is None:
                        LOGGER.warning(
                            "Ignoring upload-index result with unknown chunk_id %s",
                            chunk_id,
                        )
                        continue
                    identity = f"{original['arxiv_id']}::{chunk_id}"
                    contribution = 1.0 / (60 + int(result["rank"]))
                    current = fused.get(identity)
                    if current is None:
                        fused[identity] = {
                            **original,
                            "score": contribution,
                            "rank": int(result["rank"]),
                            "source": str(result["source"]),
                        }
                    else:
                        current["score"] += contribution
                        if contribution > current.get("_best_contribution", 0.0):
                            current["source"] = str(result["source"])
                            current["_best_contribution"] = contribution
                    fused.setdefault(identity, {}).setdefault(
                        "_best_contribution", contribution
                    )

        ranked = sorted(fused.values(), key=lambda item: -float(item["score"]))[:k]
        results = []
        for rank, item in enumerate(ranked, start=1):
            result = dict(item)
            result.pop("_best_contribution", None)
            result["rank"] = rank
            results.append(result)
        return results

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return sum(len(segment[2]) for segment in self._segments.values())


def process_uploaded_pdf(path: Path) -> list[dict[str, Any]]:
    """Process one uploaded PDF using the existing extraction/chunk helpers."""
    from researchmind.ingestion.process import chunk_text, extract_pdf

    text = extract_pdf(path)
    if not text:
        raise ValueError("PDF contains no extractable text")

    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    arxiv_id = f"upload:{file_hash}"
    title = path.stem
    return [
        {
            "chunk_id": f"{arxiv_id}::chunk-{index:04d}",
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": [],
            "published": "",
            "categories": [],
            "chunk_index": index,
            "text": chunk,
        }
        for index, chunk in enumerate(chunk_text(text))
    ]


class ApiServices:
    """Runtime dependencies shared by all requests in one application process."""

    def __init__(
        self,
        pipeline: Pipeline | None = None,
        models_loaded: bool = False,
        initialize_runtime: bool = True,
        upload_dir: Path = UPLOAD_DIR,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        upload_processor: Callable[[Path], list[dict[str, Any]]] = process_uploaded_pdf,
        upload_indexer: Callable[[str, list[dict[str, Any]]], int] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.models_loaded = models_loaded
        self.initialize_runtime = initialize_runtime
        self.upload_dir = Path(upload_dir)
        self.max_upload_bytes = max_upload_bytes
        self.upload_processor = upload_processor
        self.embedder: Any | None = None
        self.reranker: Any | None = None
        self.bm25: BM25Retriever | None = None
        self.faiss: FaissRetriever | None = None
        self.upload_indexes = UploadIndexManager()
        self._upload_indexer = upload_indexer or self.upload_indexes.add_upload
        self.jobs: dict[str, UploadJob] = {}
        self.jobs_lock = threading.RLock()
        self.query_lock = threading.Lock()

    def initialize(self) -> None:
        """Load available local components once and retain clear readiness state."""
        if not self.initialize_runtime:
            return

        self._load_workflow()
        self._load_models()
        self._load_indexes()
        self.upload_indexes.embedder = self.embedder
        pipeline_ready = self.pipeline is not None
        model_status = getattr(self.pipeline, "models_loaded", None)
        self.models_loaded = bool(
            pipeline_ready
            and self.embedder is not None
            and self.reranker is not None
            and (model_status is not False)
        )
        if not self.models_loaded:
            LOGGER.warning(
                "API started without a complete workflow/model set; /query will "
                "return 503 until the local graph and models are available"
            )

    def _load_workflow(self) -> None:
        try:
            module = importlib.import_module("researchmind.agents.graph")
        except ModuleNotFoundError as exc:
            if exc.name != "researchmind.agents.graph":
                LOGGER.warning("Workflow dependency is unavailable: %s", exc)
            else:
                LOGGER.warning("LangGraph workflow is not present yet")
            return

        runner = getattr(module, "run_pipeline", None)
        if not callable(runner):
            LOGGER.warning("agents.graph does not expose run_pipeline()")
            return

        class GraphPipeline:
            models_loaded = bool(getattr(module, "MODELS_LOADED", False))

            @staticmethod
            def run_pipeline(
                question: str, options: dict[str, Any]
            ) -> Mapping[str, Any]:
                return runner(question, options)

        self.pipeline = GraphPipeline()
        LOGGER.info("Loaded LangGraph workflow")

    def _load_models(self) -> None:
        if GGUF_MODEL_PATH is None or not GGUF_MODEL_PATH.is_file():
            LOGGER.warning(
                "Local GGUF model is not configured; skipping retrieval-model loading"
            )
            return
        try:
            from researchmind.retrieval.embeddings import Embedder

            self.embedder = Embedder()
        except (ImportError, RuntimeError, OSError) as exc:
            LOGGER.warning("Embedding model unavailable: %s", exc)
        try:
            from researchmind.retrieval.reranker import CrossEncoderReranker

            self.reranker = CrossEncoderReranker()
        except (ImportError, RuntimeError, OSError) as exc:
            LOGGER.warning("Reranker unavailable: %s", exc)

    def _load_indexes(self) -> None:
        bm25_path = BM25_INDEX_PATH
        if bm25_path.is_file():
            try:
                self.bm25 = BM25Retriever(index_path=bm25_path).load()
            except (OSError, ValueError, ImportError) as exc:
                LOGGER.warning("BM25 index unavailable: %s", exc)
        else:
            LOGGER.warning("BM25 index file is missing: %s", bm25_path)

        faiss_path = FAISS_INDEX_PATH
        if faiss_path.is_file():
            try:
                self.faiss = FaissRetriever(
                    index_path=faiss_path,
                    embedder=self.embedder,
                ).load()
            except (OSError, ValueError, ImportError) as exc:
                LOGGER.warning("FAISS index unavailable: %s", exc)
        else:
            LOGGER.warning("FAISS index file is missing: %s", faiss_path)

    def run_pipeline(
        self, question: str, options: dict[str, Any]
    ) -> Mapping[str, Any]:
        """Invoke the already-loaded graph with query options and upload overlay."""
        if not self.models_loaded or self.pipeline is None:
            raise PipelineUnavailableError(
                "Local workflow/models are not loaded; check /health"
            )
        pipeline_options = {
            **options,
            "upload_retriever": self.upload_indexes,
            "bm25_retriever": self.bm25,
            "dense_retriever": self.faiss,
            "reranker": self.reranker,
        }
        return self.pipeline.run_pipeline(question, pipeline_options)

    def create_job(self, job_id: str, files: list[str]) -> UploadJob:
        job = UploadJob(job_id=job_id, status="queued", files=list(files))
        with self.jobs_lock:
            self.jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> UploadJob | None:
        with self.jobs_lock:
            return self.jobs.get(job_id)

    def health_indexes(self) -> dict[str, int]:
        return {
            "bm25": len(self.bm25.chunks) if self.bm25 is not None else 0,
            "faiss": len(self.faiss.chunks) if self.faiss is not None else 0,
            "uploads": self.upload_indexes.chunk_count,
        }

    def update_job(self, job_id: str, **updates: Any) -> None:
        with self.jobs_lock:
            job = self.jobs[job_id]
            for name, value in updates.items():
                setattr(job, name, value)
