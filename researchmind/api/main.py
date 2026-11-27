# Part 4 | Owner: Member 2 | Module: FastAPI backend
"""Local FastAPI endpoints for uploads, retrieval queries, and health checks."""

from __future__ import annotations

import logging
import math
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from researchmind.api.models import (
    EvidenceResponse,
    HealthResponse,
    IndexCounts,
    QueryRequest,
    QueryResponse,
    StageTimings,
    UploadAcceptedResponse,
    UploadStatusResponse,
)
from researchmind.api.services import ApiServices, PipelineUnavailableError

LOGGER = logging.getLogger(__name__)

# Defaults pending Member 4's shared config.py.
API_HOST = "127.0.0.1"
API_PORT = 8000
MAX_UPLOAD_FILES = 5
MAX_TOTAL_UPLOAD_BYTES = 50 * 1024 * 1024
ALLOWED_CORS_ORIGINS = (
    "http://localhost:8501",
    "http://127.0.0.1:8501",
)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else 0.0


def _query_response(payload: Any, elapsed: float) -> QueryResponse:
    if not isinstance(payload, dict):
        raise ValueError("Pipeline must return a mapping")
    answer = payload.get("answer", payload.get("final_answer"))
    if not isinstance(answer, str):
        raise ValueError("Pipeline response is missing a string answer")

    raw_evidence = payload.get("evidence", payload.get("passages", []))
    if not isinstance(raw_evidence, list):
        raise ValueError("Pipeline evidence must be a list")
    evidence: list[EvidenceResponse] = []
    for index, item in enumerate(raw_evidence, start=1):
        if not isinstance(item, dict):
            raise ValueError("Pipeline evidence entries must be mappings")
        arxiv_id = item.get("arxiv_id")
        text = item.get("text")
        score = item.get("score")
        if not isinstance(arxiv_id, str) or not isinstance(text, str):
            raise ValueError("Evidence must include arxiv_id and text")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("Evidence must include a numeric score")
        if not math.isfinite(float(score)):
            raise ValueError("Evidence score must be finite")
        page = item.get("page", item.get("page_start"))
        evidence.append(
            EvidenceResponse(
                citation_id=str(item.get("citation_id") or f"[{index}]"),
                arxiv_id=arxiv_id,
                chunk_id=item.get("chunk_id"),
                page=page,
                section=item.get("section"),
                text=text,
                score=float(score),
            )
        )

    raw_verification = payload.get(
        "claim_verification", payload.get("verification_status")
    )
    if raw_verification is not None and not isinstance(raw_verification, list):
        raise ValueError("claim_verification must be a list or null")
    verification = (
        [dict(item) for item in raw_verification if isinstance(item, dict)]
        if raw_verification is not None
        else None
    )
    if raw_verification is not None and len(verification or []) != len(raw_verification):
        raise ValueError("claim_verification entries must be mappings")

    raw_timings = payload.get("timings", {})
    if not isinstance(raw_timings, dict):
        raise ValueError("Pipeline timings must be a mapping")
    timings = StageTimings(
        planning=_number(raw_timings.get("planning")),
        retrieval=_number(raw_timings.get("retrieval")),
        rerank=_number(raw_timings.get("rerank")),
        synthesis=_number(raw_timings.get("synthesis")),
        verification=_number(raw_timings.get("verification")),
        total=elapsed,
    )
    rounds = payload.get("retrieval_rounds", payload.get("retrieval_round", 1))
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("retrieval_rounds must be a positive integer")
    return QueryResponse(
        answer=answer,
        evidence=evidence,
        claim_verification=verification,
        retrieval_rounds=rounds,
        timings=timings,
    )


def _safe_filename(filename: str | None) -> str:
    if not filename:
        return "upload.pdf"
    return Path(filename.replace("\\", "/")).name or "upload.pdf"


def _run_upload_job(
    services: ApiServices, job_id: str, saved_files: list[tuple[Path, str]]
) -> None:
    services.update_job(job_id, status="running")
    try:
        chunks: list[dict[str, Any]] = []
        for path, _ in saved_files:
            chunks.extend(services.upload_processor(path))
        count = services._upload_indexer(job_id, chunks)
        services.update_job(job_id, status="done", chunks_indexed=count, error=None)
        LOGGER.info("Upload job %s indexed %d chunks", job_id, count)
    except Exception as exc:
        LOGGER.exception("Upload job %s failed", job_id)
        if isinstance(exc, (ValueError, RuntimeError, ImportError)):
            message = str(exc)
        else:
            message = "PDF processing or local indexing failed"
        services.update_job(job_id, status="failed", error=message)


def create_app(services: ApiServices | None = None) -> FastAPI:
    """Create an app, optionally injecting model-free services for tests."""
    runtime = services or ApiServices()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime.initialize()
        app.state.services = runtime
        LOGGER.info("ResearchMind API startup complete")
        yield
        LOGGER.info("ResearchMind API shutdown")

    application = FastAPI(
        title="ResearchMind API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_CORS_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        current: ApiServices = application.state.services
        return HealthResponse(
            models_loaded=current.models_loaded,
            indexes=IndexCounts(**current.health_indexes()),
            embedding_device=getattr(current.embedder, "device", None),
            reranker_device=getattr(current.reranker, "device", None),
        )

    @application.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        current: ApiServices = application.state.services
        if not current.query_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=503,
                detail="Query service is busy; retry shortly.",
            )

        started = time.perf_counter()
        try:
            if not current.models_loaded:
                raise PipelineUnavailableError(
                    "Local workflow/models are not loaded; check /health"
                )
            options = {"top_k": request.top_k, "mode": request.mode}
            payload = await run_in_threadpool(
                current.run_pipeline,
                request.question,
                options,
            )
            response = _query_response(payload, time.perf_counter() - started)
            LOGGER.info(
                "Query completed mode=%s rounds=%d planning=%.3fs "
                "retrieval=%.3fs rerank=%.3fs synthesis=%.3fs "
                "verification=%.3fs total=%.3fs",
                request.mode,
                response.retrieval_rounds,
                response.timings.planning,
                response.timings.retrieval,
                response.timings.rerank,
                response.timings.synthesis,
                response.timings.verification,
                response.timings.total,
            )
            return response
        except PipelineUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            LOGGER.exception("Query pipeline failed")
            raise HTTPException(
                status_code=500,
                detail="Internal server error while processing query",
            ) from exc
        finally:
            current.query_lock.release()

    @application.post(
        "/upload",
        response_model=UploadAcceptedResponse,
        status_code=202,
    )
    async def upload(
        background_tasks: BackgroundTasks,
        files: list[UploadFile] = File(...),
    ) -> UploadAcceptedResponse:
        current: ApiServices = application.state.services
        if not files:
            raise HTTPException(status_code=400, detail="At least one PDF is required")
        if len(files) > MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"Upload at most {MAX_UPLOAD_FILES} PDFs per request",
            )

        accepted: list[tuple[str, bytes]] = []
        total_size = 0
        for uploaded in files:
            filename = _safe_filename(uploaded.filename)
            if Path(filename).suffix.casefold() != ".pdf":
                raise HTTPException(
                    status_code=400,
                    detail=f"{filename} is not a PDF file",
                )
            contents = await uploaded.read(current.max_upload_bytes + 1)
            if len(contents) > current.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"{filename} exceeds the per-file upload size limit",
                )
            total_size += len(contents)
            if total_size > MAX_TOTAL_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Upload exceeds the total request size limit",
                )
            if not contents.lstrip().startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=400,
                    detail=f"{filename} does not contain a valid PDF header",
                )
            accepted.append((filename, contents))

        job_id = uuid.uuid4().hex
        job_dir = current.upload_dir / job_id
        try:
            job_dir.mkdir(parents=True, exist_ok=False)
            saved_files = []
            for index, (filename, contents) in enumerate(accepted, start=1):
                saved_path = job_dir / f"{index:02d}-{filename}"
                saved_path.write_bytes(contents)
                saved_files.append((saved_path, filename))
        except OSError as exc:
            LOGGER.exception("Could not save uploaded PDFs")
            raise HTTPException(
                status_code=500,
                detail="Could not save uploaded PDF files",
            ) from exc

        current.create_job(job_id, [filename for filename, _ in accepted])
        background_tasks.add_task(_run_upload_job, current, job_id, saved_files)
        return UploadAcceptedResponse(
            job_id=job_id,
            status="queued",
            file_count=len(saved_files),
        )

    @application.get(
        "/status/{job_id}",
        response_model=UploadStatusResponse,
    )
    async def upload_status(job_id: str) -> UploadStatusResponse:
        current: ApiServices = application.state.services
        job = current.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Upload job not found")
        return UploadStatusResponse(
            job_id=job.job_id,
            status=job.status,
            files=job.files,
            chunks_indexed=job.chunks_indexed,
            error=job.error,
        )

    return application


app = create_app()
