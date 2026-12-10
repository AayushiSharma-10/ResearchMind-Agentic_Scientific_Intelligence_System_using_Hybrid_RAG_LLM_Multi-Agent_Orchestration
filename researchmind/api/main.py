# Part 4 | Owner: Member 2 | Module: FastAPI backend
"""Local FastAPI endpoints for uploads, retrieval queries, and health checks."""

from __future__ import annotations

import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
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
from researchmind.config import (
    ALLOWED_CORS_ORIGINS,
    GGUF_MODEL_PATH,
    MAX_TOTAL_UPLOAD_BYTES,
    MAX_UPLOAD_FILES,
)
from researchmind.llm.model import LocalLLM
from researchmind.llm.prompts import estimate_tokens

LOGGER = logging.getLogger(__name__)


def _openai_model_id() -> str:
    """Stable model identifier for OpenAI-compatible clients."""
    if GGUF_MODEL_PATH is not None:
        return GGUF_MODEL_PATH.stem
    return "researchmind-local"


@lru_cache(maxsize=1)
def _shared_llm() -> LocalLLM:
    """Reuse one LocalLLM instance for OpenAI-compatible requests."""
    return LocalLLM()


def _openai_error(status_code: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if status_code < 500 else "server_error",
                "code": code,
            }
        },
    )


def _query_lock_wait_seconds() -> float:
    """Seconds a new query may wait for the single local-model slot."""
    raw_value = os.environ.get("RESEARCHMIND_QUERY_LOCK_WAIT_SECONDS", "30")
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return 30.0
    if not math.isfinite(value) or value < 0:
        return 30.0
    return value


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else 0.0


def _query_response(payload: Any, elapsed: float) -> QueryResponse:
    if not isinstance(payload, dict):
        raise TypeError("Pipeline must return a mapping")
    answer = payload.get("answer", payload.get("final_answer"))
    if not isinstance(answer, str):
        raise TypeError("Pipeline response is missing a string answer")

    raw_evidence = payload.get("evidence", payload.get("passages", []))
    if not isinstance(raw_evidence, list):
        raise TypeError("Pipeline evidence must be a list")
    evidence: list[EvidenceResponse] = []
    for index, item in enumerate(raw_evidence, start=1):
        if not isinstance(item, dict):
            raise TypeError("Pipeline evidence entries must be mappings")
        arxiv_id = item.get("arxiv_id")
        text = item.get("text")
        score = item.get("score")
        if not isinstance(arxiv_id, str) or not isinstance(text, str):
            raise TypeError("Evidence must include arxiv_id and text")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError("Evidence must include a numeric score")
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

    raw_verification = payload.get("claim_verification", payload.get("verification_status"))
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
        raise TypeError("Pipeline timings must be a mapping")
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


def _configure_logging() -> None:
    """Make application logs visible next to uvicorn's access logs."""
    raw_level = os.environ.get("RESEARCHMIND_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, raw_level, logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


def create_app(services: ApiServices | None = None) -> FastAPI:
    """Create an app, optionally injecting model-free services for tests."""
    _configure_logging()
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

    @application.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        """Minimal OpenAI-compatible model listing for local tooling."""
        return {
            "object": "list",
            "data": [
                {
                    "id": _openai_model_id(),
                    "object": "model",
                    "created": 0,
                    "owned_by": "researchmind",
                }
            ],
        }

    @application.post("/v1/chat/completions")
    async def chat_completions(payload: dict[str, Any]) -> Any:
        """OpenAI-compatible chat endpoint backed by the local GGUF model."""
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error(400, "messages must be a non-empty list", "invalid_messages")
        for index, message in enumerate(messages, start=1):
            if not isinstance(message, dict):
                return _openai_error(400, f"message {index} must be an object", "invalid_messages")
            if not isinstance(message.get("role"), str) or not isinstance(
                message.get("content"), str
            ):
                return _openai_error(
                    400,
                    f"message {index} must contain string role and content",
                    "invalid_messages",
                )

        max_tokens = payload.get("max_tokens")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
        ):
            return _openai_error(400, "max_tokens must be a positive integer", "invalid_max_tokens")
        temperature = payload.get("temperature")
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, (int, float))
        ):
            return _openai_error(400, "temperature must be a number", "invalid_temperature")

        try:
            llm = _shared_llm()
        except Exception as exc:  # noqa: BLE001 - surface model config errors as 503
            LOGGER.warning("OpenAI-compatible endpoint unavailable: %s", exc)
            return _openai_error(503, f"Local model is unavailable: {exc}", "model_unavailable")

        try:
            answer = await run_in_threadpool(
                llm.generate,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            LOGGER.exception("OpenAI-compatible generation failed")
            return _openai_error(500, f"Local model generation failed: {exc}", "generation_error")

        prompt_tokens = sum(
            estimate_tokens(str(message.get("content", ""))) for message in messages
        )
        completion_tokens = estimate_tokens(answer)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": _openai_model_id(),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @application.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        current: ApiServices = application.state.services
        # One local model can serve one query at a time.  Wait briefly for an
        # in-flight query instead of failing instantly, so a double click or a
        # Streamlit refresh does not surface as a spurious 503.
        wait_seconds = _query_lock_wait_seconds()
        if wait_seconds > 0:
            acquired = await run_in_threadpool(current.query_lock.acquire, True, wait_seconds)
        else:
            acquired = current.query_lock.acquire(blocking=False)
        if not acquired:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Another query is still running on the local model; "
                    "wait for it to finish and retry."
                ),
            )
        LOGGER.info("Query started: %s", request.question[:120])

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
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI dependency pattern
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
