"""Tests for local LLM configuration and evidence prompt construction."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from researchmind.llm.config import LocalLLMConfig
from researchmind.llm.model import LocalLLM
from researchmind.llm.prompts import (
    SYSTEM_PROMPT,
    build_evidence_messages,
    estimate_tokens,
    format_evidence_context,
    get_prompt_template,
    trim_passages_to_budget,
)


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
        repeat_penalty: float = 1.1,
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
    config = LocalLLMConfig.from_env({"RESEARCHMIND_GGUF_MODEL": "models/Qwen3-1.7B-Q4_K_M.gguf"})

    assert config.n_ctx == 2048
    assert config.n_gpu_layers == 0
    assert config.max_tokens == 256
    assert config.top_k == 20
    assert config.prompt_budget == 0


def test_local_llm_config_reads_prompt_budget() -> None:
    config = LocalLLMConfig.from_env(
        {
            "RESEARCHMIND_GGUF_MODEL": "models/Qwen3-1.7B-Q4_K_M.gguf",
            "RESEARCHMIND_LLM_PROMPT_BUDGET": "512",
        }
    )

    assert config.prompt_budget == 512
    with pytest.raises(ValueError, match="prompt_budget"):
        LocalLLMConfig(model_path=Path("m.gguf"), prompt_budget=-1)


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
    assert "at most five short bullet points" in messages[0]["content"]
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

    result = llm.generate([{"role": "user", "content": "Answer from evidence"}])

    assert result == "Supported answer [1]"
    assert fake.calls[0]["max_tokens"] == 128
    assert fake.calls[0]["temperature"] == 0.7
    assert fake.calls[0]["top_p"] == 0.8
    assert fake.calls[0]["top_k"] == 20
    assert fake.calls[0]["presence_penalty"] == 1.5
    assert fake.calls[0]["messages"][0]["content"] == "Answer from evidence"


def test_local_llm_removes_complete_and_unterminated_thinking_blocks(
    tmp_path: Path,
) -> None:
    config = LocalLLMConfig(model_path=tmp_path / "not-loaded.gguf", n_ctx=1024)

    complete = LocalLLM(
        config=config,
        model=FakeChatModel("<think>private reasoning</think>\nFinal answer [1]"),
    )
    unterminated = LocalLLM(
        config=config,
        model=FakeChatModel("<think>unfinished reasoning"),
    )

    assert complete.generate([{"role": "user", "content": "Question"}]) == "Final answer [1]"
    with pytest.raises(ValueError, match="empty response"):
        unterminated.generate([{"role": "user", "content": "Question"}])


def test_local_llm_rejects_invalid_chat_response(tmp_path: Path) -> None:
    config = LocalLLMConfig(model_path=tmp_path / "not-loaded.gguf", n_ctx=1024)
    llm = LocalLLM(config=config, model=InvalidChatModel())

    with pytest.raises(ValueError, match="invalid chat response"):
        llm.generate([{"role": "user", "content": "Question"}])


class EmptyChatModel:
    def create_chat_completion(self, **_: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "   "}}]}


def test_local_llm_rejects_empty_chat_response(tmp_path: Path) -> None:
    config = LocalLLMConfig(model_path=tmp_path / "not-loaded.gguf", n_ctx=1024)
    llm = LocalLLM(config=config, model=EmptyChatModel())

    with pytest.raises(ValueError, match="empty response"):
        llm.generate([{"role": "user", "content": "Question"}])


def test_local_llm_rejects_invalid_generation_parameters(tmp_path: Path) -> None:
    config = LocalLLMConfig(model_path=tmp_path / "not-loaded.gguf", n_ctx=1024)
    llm = LocalLLM(config=config, model=FakeChatModel())

    with pytest.raises(TypeError, match="max_tokens"):
        llm.generate([{"role": "user", "content": "Q"}], max_tokens=12.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_tokens"):
        llm.generate([{"role": "user", "content": "Q"}], max_tokens=0)
    with pytest.raises(ValueError, match="temperature"):
        llm.generate([{"role": "user", "content": "Q"}], temperature=-1.0)
    with pytest.raises(TypeError, match="messages"):
        llm.generate("not a message sequence")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Configuration validation (M3 additions)
# ---------------------------------------------------------------------------


def test_config_reads_batch_seed_and_repeat_penalty() -> None:
    config = LocalLLMConfig.from_env(
        {
            "RESEARCHMIND_GGUF_MODEL": "models/q4.gguf",
            "RESEARCHMIND_LLM_N_BATCH": "128",
            "RESEARCHMIND_LLM_REPEAT_PENALTY": "1.25",
            "RESEARCHMIND_LLM_SEED": "42",
        }
    )
    assert config.n_batch == 128
    assert config.repeat_penalty == 1.25
    assert config.seed == 42


def test_config_validates_new_parameters() -> None:
    base = {"model_path": "models/q4.gguf"}
    with pytest.raises(ValueError, match="n_batch"):
        LocalLLMConfig(**base, n_batch=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="repeat_penalty"):
        LocalLLMConfig(**base, repeat_penalty=9.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_tokens"):
        LocalLLMConfig(**base, n_ctx=512, max_tokens=512)  # type: ignore[arg-type]


def test_config_rejects_malformed_environment_numbers() -> None:
    with pytest.raises(ValueError, match="RESEARCHMIND_LLM_N_CTX"):
        LocalLLMConfig.from_env(
            {
                "RESEARCHMIND_GGUF_MODEL": "models/q4.gguf",
                "RESEARCHMIND_LLM_N_CTX": "not-a-number",
            }
        )
    with pytest.raises(ValueError, match="RESEARCHMIND_LLM_TEMPERATURE"):
        LocalLLMConfig.from_env(
            {
                "RESEARCHMIND_GGUF_MODEL": "models/q4.gguf",
                "RESEARCHMIND_LLM_TEMPERATURE": "warm",
            }
        )


# ---------------------------------------------------------------------------
# Prompt templates and token budgeting (M3 additions)
# ---------------------------------------------------------------------------


def test_prompt_template_registry() -> None:
    for task in (
        "qa",
        "summarization",
        "methodology",
        "dataset",
        "results",
        "comparative",
        "limitations",
        "gaps",
    ):
        template = get_prompt_template(task)
        assert isinstance(template, str) and template.strip()
    assert get_prompt_template("unknown-task") == SYSTEM_PROMPT


def test_estimate_tokens_scales_with_text_length() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("x" * 400) > estimate_tokens("x" * 40)
    with pytest.raises(TypeError, match="text"):
        estimate_tokens(123)  # type: ignore[arg-type]


def test_trim_passages_to_budget_keeps_highest_ranked() -> None:
    passages = [
        {"citation_id": "[1]", "text": "A" * 400},
        {"citation_id": "[2]", "text": "B" * 400},
        {"citation_id": "[3]", "text": "C" * 400},
    ]
    kept, omitted = trim_passages_to_budget(
        passages, token_budget=550, system_prompt=SYSTEM_PROMPT, question="Q"
    )
    # Budget only fits the first passage.
    assert [p["citation_id"] for p in kept] == ["[1]"]
    assert len(omitted) == 2
    assert "[2]" in omitted[0] and "omitted" in omitted[0]


def test_trim_passages_to_budget_clips_long_passages_before_accounting() -> None:
    passages = [
        {"citation_id": f"[{index}]", "text": "Relevant statement. " + ("padding " * 400)}
        for index in range(1, 5)
    ]

    kept, omitted = trim_passages_to_budget(
        passages, token_budget=2400, question="Which datasets were used?"
    )

    # Clipping first is what lets several passages fit; whole 3.2k-char chunks
    # would have left room for only one.
    assert len(kept) == 4
    assert omitted == []
    assert all(len(p["text"]) < 1700 for p in kept)


def test_trim_passages_to_budget_rejects_invalid_budget() -> None:
    with pytest.raises(ValueError, match="token_budget"):
        trim_passages_to_budget([], token_budget=0)
    with pytest.raises(TypeError, match="passages"):
        trim_passages_to_budget("not a sequence", token_budget=100)  # type: ignore[arg-type]


def test_build_evidence_messages_applies_task_and_budget() -> None:
    messages = build_evidence_messages(
        "Compare the approaches.",
        [
            {"citation_id": "[1]", "text": "A" * 400},
            {"citation_id": "[2]", "text": "B" * 400},
        ],
        task="comparative",
        token_budget=550,
    )
    assert "Compare the papers" in messages[0]["content"]
    assert "[1]" in messages[1]["content"]
    assert "B" * 400 not in messages[1]["content"]
    assert "omitted due to context limits" in messages[1]["content"]


def test_format_evidence_context_includes_authors_and_score() -> None:
    context = format_evidence_context(
        [
            {
                "citation_id": "[3]",
                "arxiv_id": "arxiv-9",
                "authors": ["A", "B", "C", "D"],
                "section": "Results",
                "page": 5,
                "score": 0.9123,
                "text": "The result.",
            }
        ]
    )
    assert "authors: A, B, C et al." in context
    assert "section: Results" in context
    assert "page: 5" in context
    assert "score: 0.912" in context


# ---------------------------------------------------------------------------
# Context-window protection (guards callers such as M4's verifier)
# ---------------------------------------------------------------------------


def _test_config() -> LocalLLMConfig:
    return LocalLLMConfig.from_env({"RESEARCHMIND_GGUF_MODEL": "models/test.gguf"})


class OverflowOnceModel(FakeChatModel):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    def create_chat_completion(self, **kwargs: Any) -> dict[str, Any]:
        self.attempts += 1
        if self.attempts == 1:
            raise ValueError("Requested tokens (8470) exceed context window of 2048")
        return super().create_chat_completion(**kwargs)


def test_generate_trims_oversized_evidence_prompt() -> None:
    model = FakeChatModel()
    llm = LocalLLM(config=_test_config(), model=model)
    long_evidence = "E" * 20_000 + "\nReturn JSON only."

    answer = llm.generate([{"role": "user", "content": long_evidence}])

    assert answer == "Answer [1]"
    sent = model.calls[0]["messages"][-1]["content"]
    assert len(sent) < len(long_evidence)
    assert "Evidence truncated" in sent
    assert sent.endswith("Return JSON only.")


def test_generate_retries_with_smaller_prompt_after_context_overflow() -> None:
    model = OverflowOnceModel()
    llm = LocalLLM(config=_test_config(), model=model)

    answer = llm.generate([{"role": "user", "content": "F" * 12_000}])

    assert answer == "Answer [1]"
    assert model.attempts == 2
    assert len(model.calls) == 1
    assert len(model.calls[0]["messages"][-1]["content"]) < 12_000


def test_generate_enforces_explicit_prompt_budget(tmp_path: Path) -> None:
    config = LocalLLMConfig(
        model_path=tmp_path / "not-loaded.gguf",
        n_ctx=4096,
        max_tokens=128,
        prompt_budget=400,
    )
    model = FakeChatModel()
    llm = LocalLLM(config=config, model=model)
    prompt = "Evidence sentence. " * 500 + "\nReturn JSON only."

    llm.generate([{"role": "user", "content": prompt}])

    sent = model.calls[0]["messages"][-1]["content"]
    assert len(sent) < len(prompt)
    assert sent.endswith("Return JSON only.")


# ---------------------------------------------------------------------------
# Evidence formatting stays fast on CPU-only inference
# ---------------------------------------------------------------------------


def test_format_evidence_context_clips_very_long_passages() -> None:
    long_text = " ".join(["evidence"] * 3_000)

    context = format_evidence_context([{"citation_id": "[1]", "text": long_text}])

    assert "[1]" in context
    assert "characters omitted for length" in context
    assert len(context) < 4_000


def test_format_evidence_context_respects_passage_char_override(monkeypatch) -> None:
    monkeypatch.setenv("RESEARCHMIND_MAX_PASSAGE_CHARS", "300")
    text = " ".join(["word"] * 400)

    context = format_evidence_context([{"citation_id": "[2]", "text": text}])

    assert "characters omitted for length" in context
    assert len(context) < 400


def test_format_evidence_context_focuses_on_question_terms() -> None:
    filler = "Unrelated background sentence about index structures and storage. " * 40
    relevant = "The CNN models were trained on MNIST and CIFAR-10 with dropout. "
    text = filler + relevant + filler

    context = format_evidence_context(
        [{"citation_id": "[4]", "text": text}],
        question="Which CNN models and datasets were used?",
    )

    assert "MNIST" in context
    assert "CIFAR-10" in context
    assert len(context) < 2_200


def test_max_passage_chars_falls_back_on_invalid_value(monkeypatch) -> None:
    from researchmind.llm.prompts import DEFAULT_MAX_PASSAGE_CHARS, max_passage_chars

    monkeypatch.setenv("RESEARCHMIND_MAX_PASSAGE_CHARS", "not-a-number")
    assert max_passage_chars() == DEFAULT_MAX_PASSAGE_CHARS

    monkeypatch.setenv("RESEARCHMIND_MAX_PASSAGE_CHARS", "10")
    assert max_passage_chars() == DEFAULT_MAX_PASSAGE_CHARS


# ---------------------------------------------------------------------------
# Optional real-model smoke test (never required for the ordinary suite)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("RESEARCHMIND_GGUF_MODEL"),
    reason="Set RESEARCHMIND_GGUF_MODEL to run the local GGUF smoke test",
)
def test_local_gguf_model_smoke() -> None:
    """Exercise a real GGUF file; requires llama-cpp-python and a local model."""
    config = LocalLLMConfig.from_env()
    llm = LocalLLM(config=config)
    answer = llm.generate([{"role": "user", "content": "Reply with OK."}])
    assert answer.strip()
