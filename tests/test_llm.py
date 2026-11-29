"""Tests for local LLM configuration and evidence prompt construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from researchmind.llm.config import LocalLLMConfig
from researchmind.llm.model import LocalLLM
from researchmind.llm.prompts import build_evidence_messages, format_evidence_context


class FakeChatModel:
    def __init__(self, content: str = "Answer [1]") -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    def create_chat_completion(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "presence_penalty": presence_penalty,
            }
        )
        return {"choices": [{"message": {"content": self.content}}]}


class InvalidChatModel:
    def create_chat_completion(self, **_: Any) -> dict[str, Any]:
        return {"choices": []}


def test_local_llm_config_reads_environment_values() -> None:
    config = LocalLLMConfig.from_env(
        {
            "RESEARCHMIND_GGUF_MODEL": "models/research-Q4_K_M.gguf",
            "RESEARCHMIND_LLM_N_CTX": "2048",
            "RESEARCHMIND_LLM_N_THREADS": "4",
            "RESEARCHMIND_LLM_N_GPU_LAYERS": "0",
            "RESEARCHMIND_LLM_MAX_TOKENS": "256",
            "RESEARCHMIND_LLM_TEMPERATURE": "0.7",
            "RESEARCHMIND_LLM_TOP_P": "0.8",
            "RESEARCHMIND_LLM_TOP_K": "20",
            "RESEARCHMIND_LLM_PRESENCE_PENALTY": "1.5",
        }
    )

    assert config.model_path == Path("models/research-Q4_K_M.gguf")
    assert config.n_ctx == 2048
    assert config.n_threads == 4
    assert config.n_gpu_layers == 0
    assert config.max_tokens == 256
    assert config.temperature == 0.7
    assert config.top_p == 0.8
    assert config.top_k == 20
    assert config.presence_penalty == 1.5


def test_local_llm_config_requires_model_path() -> None:
    with pytest.raises(ValueError, match="RESEARCHMIND_GGUF_MODEL"):
        LocalLLMConfig.from_env({})


def test_local_llm_config_uses_cpu_friendly_defaults() -> None:
    config = LocalLLMConfig.from_env(
        {"RESEARCHMIND_GGUF_MODEL": "models/Qwen3-1.7B-Q4_K_M.gguf"}
    )

    assert config.n_ctx == 2048
    assert config.n_gpu_layers == 0
    assert config.max_tokens == 256
    assert config.top_k == 20


def test_format_evidence_context_keeps_citation_and_source_metadata() -> None:
    context = format_evidence_context(
        [
            {
                "citation_id": "[7]",
                "arxiv_id": "arxiv-123",
                "chunk_id": "arxiv-123::chunk-0002",
                "title": "Evidence-backed retrieval",
                "page_start": 3,
                "page_end": 4,
                "text": "The exact retrieved passage.",
            }
        ]
    )

    assert "[7]" in context
    assert "paper: arxiv-123" in context
    assert "chunk: arxiv-123::chunk-0002" in context
    assert "pages: 3-4" in context
    assert "The exact retrieved passage." in context


def test_prompt_builder_handles_empty_evidence_and_rejects_empty_question() -> None:
    messages = build_evidence_messages("What does the corpus show?", [])

    assert len(messages) == 2
    assert "only the supplied evidence" in messages[0]["content"]
    assert "No retrieved evidence passages were provided." in messages[1]["content"]
    with pytest.raises(ValueError, match="question"):
        build_evidence_messages("  ", [])


def test_local_llm_generate_uses_config_and_returns_assistant_text(
    tmp_path: Path,
) -> None:
    config = LocalLLMConfig(
        model_path=tmp_path / "not-loaded.gguf",
        n_ctx=1024,
        max_tokens=128,
        temperature=0.7,
    )
    fake = FakeChatModel("  Supported answer [1]  ")
    llm = LocalLLM(config=config, model=fake)

    result = llm.generate(
        [{"role": "user", "content": "Answer from evidence"}]
    )

    assert result == "Supported answer [1]"
    assert fake.calls[0]["max_tokens"] == 128
    assert fake.calls[0]["temperature"] == 0.7
    assert fake.calls[0]["top_p"] == 0.8
    assert fake.calls[0]["top_k"] == 20
    assert fake.calls[0]["presence_penalty"] == 1.5
    assert fake.calls[0]["messages"][0]["content"] == "Answer from evidence"


def test_local_llm_rejects_invalid_chat_response(tmp_path: Path) -> None:
    config = LocalLLMConfig(model_path=tmp_path / "not-loaded.gguf", n_ctx=1024)
    llm = LocalLLM(config=config, model=InvalidChatModel())

    with pytest.raises(ValueError, match="invalid chat response"):
        llm.generate([{"role": "user", "content": "Question"}])
