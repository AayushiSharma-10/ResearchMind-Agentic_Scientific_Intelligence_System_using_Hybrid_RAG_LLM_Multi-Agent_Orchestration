"""Shared runtime settings for ResearchMind services and workflow agents."""

from __future__ import annotations

import math
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path_setting(name: str, default: Path) -> Path:
    raw_value = os.environ.get(name)
    path = Path(raw_value).expanduser() if raw_value else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _string_setting(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _int_setting(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{name} must be {bound}")
    return value


def _float_setting(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _origins_setting() -> tuple[str, ...]:
    default = "http://localhost:8501,http://127.0.0.1:8501"
    raw_value = os.environ.get("RESEARCHMIND_ALLOWED_CORS_ORIGINS", default)
    return tuple(origin.strip() for origin in raw_value.split(",") if origin.strip())


DATA_DIR = _path_setting("RESEARCHMIND_DATA_DIR", PROJECT_ROOT / "data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = _path_setting("RESEARCHMIND_INDEX_DIR", DATA_DIR / "indexes")
UPLOAD_DIR = _path_setting("RESEARCHMIND_UPLOAD_DIR", DATA_DIR / "uploads")

BM25_INDEX_PATH = _path_setting(
    "RESEARCHMIND_BM25_INDEX_PATH", INDEX_DIR / "bm25.pkl"
)
FAISS_INDEX_PATH = _path_setting(
    "RESEARCHMIND_FAISS_INDEX_PATH", INDEX_DIR / "faiss_store.npz"
)
EMBEDDING_CACHE_PATH = _path_setting(
    "RESEARCHMIND_EMBEDDING_CACHE_PATH", INDEX_DIR / "embedding_cache.npz"
)

EMBEDDING_MODEL_NAME = _string_setting(
    "RESEARCHMIND_EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"
)
RERANKER_MODEL_NAME = _string_setting(
    "RESEARCHMIND_RERANKER_MODEL_NAME",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)
RERANKER_BATCH_SIZE = _int_setting(
    "RESEARCHMIND_RERANKER_BATCH_SIZE", 8, minimum=1
)

API_HOST = _string_setting("RESEARCHMIND_API_HOST", "127.0.0.1")
API_PORT = _int_setting("RESEARCHMIND_API_PORT", 8000, minimum=1, maximum=65535)
ALLOWED_CORS_ORIGINS = _origins_setting()
MAX_UPLOAD_FILES = _int_setting("RESEARCHMIND_MAX_UPLOAD_FILES", 5, minimum=1)
MAX_UPLOAD_BYTES = _int_setting(
    "RESEARCHMIND_MAX_UPLOAD_BYTES", 25 * 1024 * 1024, minimum=1
)
MAX_TOTAL_UPLOAD_BYTES = _int_setting(
    "RESEARCHMIND_MAX_TOTAL_UPLOAD_BYTES", 50 * 1024 * 1024, minimum=1
)

CANDIDATES_K = _int_setting("RESEARCHMIND_CANDIDATES_K", 20, minimum=1)
FINAL_K = _int_setting("RESEARCHMIND_FINAL_K", 5, minimum=1)
MAX_RETRIEVAL_ROUNDS = _int_setting(
    "RESEARCHMIND_MAX_RETRIEVAL_ROUNDS", 2, minimum=1
)
MAX_SUB_QUERIES = _int_setting("RESEARCHMIND_MAX_SUB_QUERIES", 4, minimum=1)
RRF_K = _int_setting("RESEARCHMIND_RRF_K", 60, minimum=0)
MIN_EVIDENCE_PASSAGES = _int_setting(
    "RESEARCHMIND_MIN_EVIDENCE_PASSAGES", 2, minimum=1
)
MIN_EVIDENCE_SCORE = _float_setting("RESEARCHMIND_MIN_EVIDENCE_SCORE", 0.0)

_gguf_model = os.environ.get("RESEARCHMIND_GGUF_MODEL", "").strip()
GGUF_MODEL_PATH = (
    _path_setting("RESEARCHMIND_GGUF_MODEL", PROJECT_ROOT / "models" / "model.gguf")
    if _gguf_model
    else None
)