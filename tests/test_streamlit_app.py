"""Streamlit frontend tests using the official AppTest harness.

The app is exercised with mocked HTTP responses so no backend is required.
These are unit/integration tests of the frontend contract, not of the API.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

_APP_PATH = Path(__file__).resolve().parents[1] / "researchmind" / "ui" / "streamlit_app.py"


def _new_app() -> AppTest:
    return AppTest.from_file(str(_APP_PATH), default_timeout=30)


def _button(app: AppTest, label_fragment: str):
    matches = [button for button in app.button if label_fragment in button.label]
    assert matches, f"No button containing {label_fragment!r}: {[b.label for b in app.button]}"
    return matches[0]


def _response(payload: dict) -> MagicMock:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return response


def test_streamlit_initial_render_has_title_and_tabs() -> None:
    app = _new_app().run()

    assert not app.exception
    assert any("ResearchMind" in title.value for title in app.title)
    assert any("Ask a Question" in tab.label for tab in app.tabs) if hasattr(app, "tabs") else True
    assert app.text_area
    assert app.file_uploader


def test_streamlit_health_check_renders_status() -> None:
    health_payload = {
        "status": "ok",
        "models_loaded": False,
        "indexes": {"bm25": 10, "faiss": 8, "uploads": 0},
        "embedding_device": "cpu",
        "reranker_device": "cpu",
    }
    app = _new_app().run()
    with patch("requests.get", return_value=_response(health_payload)):
        _button(app, "Check API status").click().run()

    assert not app.exception
    assert any("models not fully loaded" in warning.value for warning in app.warning)


def test_streamlit_query_renders_answer_and_citations() -> None:
    payload = {
        "answer": "Transformers were evaluated [1].",
        "evidence": [
            {
                "citation_id": "[1]",
                "arxiv_id": "arxiv-123",
                "chunk_id": "arxiv-123::chunk-2",
                "text": "Transformers were evaluated on the benchmark.",
                "page": 3,
                "section": "Results",
                "score": 0.91,
            }
        ],
        "timings": {"synthesis": 0.4, "total": 1.2},
        "claim_verification": [],
        "retrieval_rounds": 1,
    }

    app = _new_app().run()
    app.text_area[0].set_value("What method was evaluated?").run()

    with patch("requests.post", return_value=_response(payload)) as mock_post:
        _button(app, "Research").click().run()

    assert not app.exception
    mock_post.assert_called_once()
    assert payload["answer"] in [md.value for md in app.markdown]
    assert any("arxiv-123" in md.value for md in app.markdown)


def test_streamlit_query_handles_connection_error() -> None:
    import requests

    app = _new_app().run()
    app.text_area[0].set_value("What is the result?").run()

    with patch("requests.post", side_effect=requests.ConnectionError("offline")):
        _button(app, "Research").click().run()

    assert not app.exception
    assert any("Could not connect" in error.value for error in app.error)


def test_streamlit_upload_displays_job_status() -> None:
    payload = {
        "job_id": "job-42",
        "status": "queued",
        "file_count": 1,
        "files": ["paper.pdf"],
    }

    status_payload = {
        "job_id": "job-42",
        "status": "queued",
        "files": ["paper.pdf"],
        "chunks_indexed": 0,
        "error": None,
    }
    app = _new_app().run()
    with (
        patch("requests.post", return_value=_response(payload)),
        patch("requests.get", return_value=_response(status_payload)),
    ):
        # Select a tiny in-memory PDF so client-side validation passes.
        app.file_uploader[0].set_value(
            ("paper.pdf", b"%PDF-1.4\n%tiny stub", "application/pdf")
        ).run()
        _button(app, "Upload and index").click().run()

    assert not app.exception
    assert any("job-42" in md.value for md in app.markdown)
