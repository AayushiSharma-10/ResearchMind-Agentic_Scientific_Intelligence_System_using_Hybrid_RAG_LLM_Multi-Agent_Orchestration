# Part 4 | Owner: Member 2 | Module: API tests
"""Model-free tests for the local FastAPI endpoints."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from researchmind.api.main import create_app
from researchmind.api.services import ApiServices, MockPipeline, UploadJob


class FakePipeline:
    models_loaded = True

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def run_pipeline(self, question: str, options: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((question, options))
        if self.error is not None:
            raise self.error
        return {
            "answer": "A grounded answer [1].",
            "evidence": [
                {
                    "citation_id": "[1]",
                    "arxiv_id": "paper-1",
                    "chunk_id": "paper-1::chunk-0000",
                    "page": 2,
                    "section": "Results",
                    "text": "Supporting passage.",
                    "score": 0.91,
                }
            ],
            "claim_verification": [{"claim": "Claim", "status": "supported"}],
            "retrieval_rounds": 2,
            "timings": {
                "planning": 0.1,
                "retrieval": 0.2,
                "rerank": 0.03,
                "synthesis": 0.4,
                "verification": 0.1,
            },
        }


class BlockingPipeline(FakePipeline):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def run_pipeline(self, question: str, options: dict[str, Any]) -> dict[str, Any]:
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test pipeline was not released")
        return super().run_pipeline(question, options)


class FakeUploadIndexer:
    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []

    def __call__(self, job_id: str, chunks: list[dict[str, Any]]) -> int:
        self.chunks.extend(chunks)
        return len(chunks)


def _process_pdf(path: Path) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "upload:test::chunk-0000",
            "arxiv_id": "upload:test",
            "title": path.stem,
            "text": "Extracted upload text",
            "score": 0.0,
            "rank": 1,
            "source": "faiss",
        }
    ]


@pytest.fixture
def api_runtime(tmp_path: Path):
    pipeline = FakePipeline()
    indexer = FakeUploadIndexer()
    services = ApiServices(
        pipeline=pipeline,
        models_loaded=True,
        initialize_runtime=False,
        upload_dir=tmp_path / "uploads",
        max_upload_bytes=32,
        upload_processor=_process_pdf,
        upload_indexer=indexer,
    )
    application = create_app(services)
    with TestClient(application) as client:
        yield client, services, pipeline, indexer


def test_health_reports_ready_state_and_index_counts(api_runtime) -> None:
    client, _, _, _ = api_runtime

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["models_loaded"] is True
    assert response.json()["indexes"] == {"bm25": 0, "faiss": 0, "uploads": 0}


def test_openai_models_endpoint_lists_local_model(api_runtime) -> None:
    client, _, _, _ = api_runtime

    response = client.get("/v1/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "list"
    assert payload["data"][0]["object"] == "model"
    assert isinstance(payload["data"][0]["id"], str) and payload["data"][0]["id"]


def test_openai_chat_completions_uses_shared_model(api_runtime, monkeypatch) -> None:
    client, _, _, _ = api_runtime

    class FakeLLM:
        def generate(self, messages, *, max_tokens=None, temperature=None):
            assert messages == [{"role": "user", "content": "Hi"}]
            return "Hello [1]."

    monkeypatch.setattr("researchmind.api.main._shared_llm", lambda: FakeLLM())

    response = client.post(
        "/v1/chat/completions",
        json={"model": "local", "messages": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["content"] == "Hello [1]."
    assert payload["usage"]["total_tokens"] > 0


def test_openai_chat_completions_rejects_bad_messages(api_runtime) -> None:
    client, _, _, _ = api_runtime

    response = client.post("/v1/chat/completions", json={"messages": []})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_messages"


def test_default_startup_degrades_gracefully_without_models_or_graph() -> None:
    with TestClient(create_app()) as client:
        health = client.get("/health")
        query = client.post("/query", json={"question": "question"})

    assert health.status_code == 200
    assert health.json()["models_loaded"] is False
    assert query.status_code == 503


def test_query_success_returns_evidence_verification_and_timings(api_runtime) -> None:
    client, services, pipeline, _ = api_runtime

    response = client.post(
        "/query",
        json={"question": "What supports the claim?", "top_k": 4, "mode": "hybrid"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "A grounded answer [1]."
    assert payload["evidence"][0]["arxiv_id"] == "paper-1"
    assert payload["evidence"][0]["citation_id"] == "[1]"
    assert payload["claim_verification"][0]["status"] == "supported"
    assert payload["retrieval_rounds"] == 2
    assert payload["timings"]["planning"] == 0.1
    assert payload["timings"]["total"] >= 0
    assert pipeline.calls[0][1]["top_k"] == 4
    assert pipeline.calls[0][1]["mode"] == "hybrid"
    assert pipeline.calls[0][1]["upload_retriever"] is services.upload_indexes


@pytest.mark.parametrize(
    "question",
    ["", " " * 3, "q" * 4001],
)
def test_query_rejects_empty_or_overlong_questions(api_runtime, question: str) -> None:
    client, _, _, _ = api_runtime

    response = client.post("/query", json={"question": question})

    assert response.status_code == 422


def test_query_returns_503_when_models_are_not_loaded(tmp_path: Path) -> None:
    services = ApiServices(
        pipeline=MockPipeline(),
        models_loaded=False,
        initialize_runtime=False,
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(create_app(services)) as client:
        response = client.post("/query", json={"question": "question"})

    assert response.status_code == 503
    assert "not loaded" in response.json()["detail"]


def test_query_pipeline_exception_is_safe(api_runtime, tmp_path: Path) -> None:
    services = ApiServices(
        pipeline=FakePipeline(error=RuntimeError("private internal details")),
        models_loaded=True,
        initialize_runtime=False,
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(create_app(services)) as client:
        response = client.post("/query", json={"question": "question"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error while processing query"
    assert "private internal details" not in response.text


def test_upload_valid_pdf_is_queued_and_processed(api_runtime) -> None:
    client, services, _, indexer = api_runtime

    response = client.post(
        "/upload",
        files={"files": ("paper.pdf", b"%PDF-1.4 fake test document", "application/pdf")},
    )

    assert response.status_code == 202
    accepted = response.json()
    assert accepted["status"] == "queued"
    status = client.get(f"/status/{accepted['job_id']}")
    assert status.status_code == 200
    assert status.json()["status"] == "done"
    assert status.json()["chunks_indexed"] == 1
    assert indexer.chunks[0]["arxiv_id"] == "upload:test"
    assert services.get_job(accepted["job_id"]) is not None


def test_upload_rejects_non_pdf_and_oversized_file(api_runtime) -> None:
    client, _, _, _ = api_runtime

    wrong_type = client.post(
        "/upload",
        files={"files": ("notes.txt", b"not a pdf", "text/plain")},
    )
    too_large = client.post(
        "/upload",
        files={"files": ("large.pdf", b"%PDF-" + b"x" * 40, "application/pdf")},
    )

    assert wrong_type.status_code == 400
    assert "not a PDF" in wrong_type.json()["detail"]
    assert too_large.status_code == 413
    assert "size limit" in too_large.json()["detail"]


@pytest.mark.parametrize("status", ["queued", "running", "done", "failed"])
def test_upload_status_returns_each_job_state(api_runtime, status: str) -> None:
    client, services, _, _ = api_runtime
    job = UploadJob(job_id=f"job-{status}", status=status, files=["paper.pdf"])
    services.jobs[job.job_id] = job

    response = client.get(f"/status/{job.job_id}")

    assert response.status_code == 200
    assert response.json()["status"] == status


def test_status_unknown_job_returns_404(api_runtime) -> None:
    client, _, _, _ = api_runtime

    response = client.get("/status/does-not-exist")

    assert response.status_code == 404


def test_concurrent_query_returns_busy_response(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RESEARCHMIND_QUERY_LOCK_WAIT_SECONDS", "0")
    pipeline = BlockingPipeline()
    services = ApiServices(
        pipeline=pipeline,
        models_loaded=True,
        initialize_runtime=False,
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(create_app(services)) as client, ThreadPoolExecutor(max_workers=1) as executor:
        first_request = executor.submit(client.post, "/query", json={"question": "first"})
        assert pipeline.started.wait(timeout=2)
        busy_response = client.post("/query", json={"question": "second"})
        pipeline.release.set()
        first_response = first_request.result(timeout=5)

    assert busy_response.status_code == 503
    assert "Another query is still running" in busy_response.json()["detail"]
    assert first_response.status_code == 200


def test_concurrent_query_waits_for_running_query(tmp_path: Path) -> None:
    pipeline = BlockingPipeline()
    services = ApiServices(
        pipeline=pipeline,
        models_loaded=True,
        initialize_runtime=False,
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(create_app(services)) as client, ThreadPoolExecutor(max_workers=1) as executor:
        first_request = executor.submit(client.post, "/query", json={"question": "first"})
        assert pipeline.started.wait(timeout=2)
        pipeline.release.set()
        second_response = client.post("/query", json={"question": "second"})
        first_response = first_request.result(timeout=5)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
