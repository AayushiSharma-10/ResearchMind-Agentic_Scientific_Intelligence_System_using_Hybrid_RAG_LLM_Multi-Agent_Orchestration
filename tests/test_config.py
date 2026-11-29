"""Tests for shared runtime configuration defaults."""

from __future__ import annotations

from pathlib import Path

from researchmind import config


def test_default_paths_are_project_rooted_and_model_names_are_set() -> None:
    assert config.BM25_INDEX_PATH == config.PROJECT_ROOT / "data" / "indexes" / "bm25.pkl"
    assert config.FAISS_INDEX_PATH == (
        config.PROJECT_ROOT / "data" / "indexes" / "faiss_store.npz"
    )
    assert config.EMBEDDING_CACHE_PATH.is_absolute()
    assert config.EMBEDDING_MODEL_NAME == "BAAI/bge-small-en-v1.5"
    assert config.RERANKER_MODEL_NAME == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert config.MAX_RETRIEVAL_ROUNDS >= 1


def test_relative_path_settings_resolve_from_project_root(monkeypatch) -> None:
    monkeypatch.setenv("RESEARCHMIND_TEST_RELATIVE_PATH", "models/model.gguf")

    actual = config._path_setting(
        "RESEARCHMIND_TEST_RELATIVE_PATH", Path("fallback.gguf")
    )

    assert actual == (config.PROJECT_ROOT / "models" / "model.gguf").resolve()
