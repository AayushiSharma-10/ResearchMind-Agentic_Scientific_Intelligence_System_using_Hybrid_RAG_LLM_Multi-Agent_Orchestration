"""ResearchMind Streamlit frontend — M3 implementation.

Communicates exclusively through the M2 FastAPI backend at RESEARCHMIND_API_URL
(default: http://127.0.0.1:8000).  No backend processing is duplicated here.

Workflow
--------
1. Upload Research Papers  →  POST /upload  →  poll GET /status/{job_id}
2. Enter Research Question →  POST /query
3. View Grounded Answer    →  display answer + inline citation explorer

Error handling
--------------
API unavailable, upload rejected, query timeout, missing evidence metadata —
all produce clear user-facing messages.  Session state prevents duplicate
uploads and re-submissions.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_API_URL = os.environ.get("RESEARCHMIND_API_URL", "http://127.0.0.1:8000")
_REQUEST_TIMEOUT_UPLOAD = 120  # seconds
_REQUEST_TIMEOUT_QUERY = 300  # seconds (LLM can be slow)
_REQUEST_TIMEOUT_STATUS = 10
_REQUEST_TIMEOUT_HEALTH = 8


def _error_detail(exc: requests.HTTPError) -> str:
    """Extract an API error detail without trusting the response shape."""
    response = exc.response
    if response is None:
        return ""
    try:
        payload = response.json()
    except ValueError:
        return ""
    detail = payload.get("detail", "") if isinstance(payload, dict) else ""
    return str(detail)


_MAX_PDF_SIZE_MB = 25
_MAX_UPLOAD_FILES = 5
_STATUS_POLL_ATTEMPTS = 20
_STATUS_POLL_INTERVAL = 2.0  # seconds between polls

# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 ResearchMind")
st.caption(
    "Agentic Scientific Intelligence System — "
    "ask evidence-grounded questions about your research papers."
)
st.markdown(
    """
    **How it works:** Upload scientific PDFs → wait for indexing →
    enter your research question → view a grounded answer with traceable citations.
    """,
    help=(
        "ResearchMind uses hybrid BM25 + dense retrieval, local LLM generation, "
        "and claim verification to produce citations you can inspect."
    ),
)

# ---------------------------------------------------------------------------
# Sidebar — API configuration and status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader("⚙️ API Settings")
    api_url = st.text_input("API URL", value=DEFAULT_API_URL).rstrip("/")

    health_placeholder = st.empty()

    if st.button("🔄 Check API status", use_container_width=True):
        with st.spinner("Contacting API…"):
            try:
                resp = requests.get(f"{api_url}/health", timeout=_REQUEST_TIMEOUT_HEALTH)
                resp.raise_for_status()
                health = resp.json()
                st.session_state["_health"] = health
            except requests.ConnectionError:
                st.error("❌ API is not reachable. Is the server running?")
                st.session_state.pop("_health", None)
            except requests.Timeout:
                st.error("❌ API health check timed out.")
                st.session_state.pop("_health", None)
            except requests.RequestException as exc:
                st.error(f"❌ API error: {exc}")
                st.session_state.pop("_health", None)

    health = st.session_state.get("_health")
    if health:
        models_ok = health.get("models_loaded", False)
        if models_ok:
            st.success("✅ API reachable")
        else:
            st.warning("⚠️ API reachable but models not fully loaded")
        idx = health.get("indexes", {})
        st.markdown(
            f"**BM25 chunks:** {idx.get('bm25', 0)}  \n"
            f"**FAISS chunks:** {idx.get('faiss', 0)}  \n"
            f"**Upload chunks:** {idx.get('uploads', 0)}"
        )
        if health.get("embedding_device"):
            st.caption(f"Embedding device: {health['embedding_device']}")
        if health.get("reranker_device"):
            st.caption(f"Reranker device: {health['reranker_device']}")

    st.divider()
    st.caption(
        "ResearchMind answers are grounded in retrieved evidence only. "
        "Always verify critical claims against original papers."
    )

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------

tab_query, tab_upload = st.tabs(["🔍 Ask a Question", "📄 Upload Papers"])

# ===========================================================================
# TAB 1 — Research Question
# ===========================================================================

with tab_query:
    st.subheader("Research Question")

    col_q, col_opts = st.columns([3, 1])
    with col_q:
        question = st.text_area(
            "Enter your research question",
            height=120,
            max_chars=4000,
            placeholder=(
                "e.g. What are the major differences between transformer-based "
                "and CNN-based medical image classification approaches?"
            ),
        )
    with col_opts:
        mode = st.selectbox(
            "Retrieval mode",
            ["hybrid", "bm25", "dense"],
            help=(
                "hybrid: BM25 + dense fusion (recommended)\n"
                "bm25: keyword-based only\n"
                "dense: semantic embedding only"
            ),
        )
        top_k = st.slider(
            "Evidence passages",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of evidence passages to retrieve and pass to the LLM.",
        )

    can_submit = bool(question.strip())
    submit_btn = st.button(
        "🚀 Research",
        type="primary",
        disabled=not can_submit,
        use_container_width=True,
    )

    if submit_btn and can_submit:
        # Prevent duplicate submissions by keying on the question text
        last_q = st.session_state.get("_last_query_question", "")
        if question.strip() == last_q.strip() and "researchmind_result" in st.session_state:
            st.info("ℹ️ Showing cached result for the same question. Clear to re-query.")
        else:
            st.session_state["_last_query_question"] = question.strip()
            with st.spinner("Querying the ResearchMind pipeline… (this may take a minute)"):
                try:
                    resp = requests.post(
                        f"{api_url}/query",
                        json={"question": question, "mode": mode, "top_k": top_k},
                        timeout=_REQUEST_TIMEOUT_QUERY,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    st.session_state["researchmind_result"] = result
                except requests.ConnectionError:
                    st.error("❌ Could not connect to the API. Check the API URL in the sidebar.")
                    st.session_state.pop("researchmind_result", None)
                except requests.Timeout:
                    st.error(
                        "❌ Query timed out after 5 minutes. "
                        "The model may still be loading — try again shortly."
                    )
                    st.session_state.pop("researchmind_result", None)
                except requests.HTTPError as exc:
                    code = exc.response.status_code if exc.response is not None else "?"
                    detail = _error_detail(exc)
                    if code == 503:
                        st.error(
                            f"❌ Service unavailable (503): {detail or 'Models may not be loaded.'} "
                            "Check /health in the sidebar."
                        )
                    else:
                        st.error(f"❌ Query failed ({code}): {detail or exc}")
                    st.session_state.pop("researchmind_result", None)
                except requests.RequestException as exc:
                    st.error(f"❌ Query failed: {exc}")
                    st.session_state.pop("researchmind_result", None)
                except ValueError as exc:
                    st.error(f"❌ Invalid response from API: {exc}")
                    st.session_state.pop("researchmind_result", None)

    # --- Results display ---
    result = st.session_state.get("researchmind_result")
    if result:
        st.divider()

        # Answer
        answer = result.get("answer", "")
        if answer:
            st.subheader("📝 Answer")
            # Insufficient evidence notice
            if "No retrieved evidence" in answer or not result.get("evidence", []):
                st.warning(
                    "⚠️ Insufficient evidence was retrieved for this question. "
                    "Try uploading relevant PDFs or rephrasing the query."
                )
            st.markdown(answer)
        else:
            st.warning("The pipeline returned an empty answer.")

        # Timings
        timings = result.get("timings", {})
        if timings:
            with st.expander("⏱️ Pipeline timings", expanded=False):
                cols = st.columns(6)
                labels = [
                    ("Planning", "planning"),
                    ("Retrieval", "retrieval"),
                    ("Rerank", "rerank"),
                    ("Synthesis", "synthesis"),
                    ("Verification", "verification"),
                    ("Total", "total"),
                ]
                for col, (label, key) in zip(cols, labels):
                    val = timings.get(key, 0.0)
                    col.metric(label, f"{val:.2f}s")

        # Evidence & citations
        evidence = result.get("evidence", [])
        if evidence:
            st.subheader("📚 Evidence & Citations")
            for passage in evidence:
                cid = passage.get("citation_id", "?")
                arxiv_id = passage.get("arxiv_id", "?")
                score = passage.get("score", 0.0)
                title_label = f"{cid} · {arxiv_id}"

                # Try to get additional metadata
                page = passage.get("page")
                section = passage.get("section")
                chunk_id = passage.get("chunk_id")

                extra = []
                if page is not None:
                    extra.append(f"p.{page}")
                if section:
                    extra.append(section)
                if extra:
                    title_label += " · " + " | ".join(extra)
                title_label += f" · score {score:.3f}"

                with st.expander(title_label, expanded=False):
                    # Metadata table
                    md_rows: list[tuple[str, str]] = []
                    if arxiv_id and arxiv_id != "?":
                        md_rows.append(("Paper ID / arXiv", arxiv_id))
                    if chunk_id:
                        md_rows.append(("Chunk ID", chunk_id))
                    if page is not None:
                        md_rows.append(("Page", str(page)))
                    if section:
                        md_rows.append(("Section", section))

                    if md_rows:
                        for label, val in md_rows:
                            st.markdown(f"**{label}:** `{val}`")

                    # Evidence text
                    st.markdown("**Evidence passage:**")
                    st.markdown(
                        f"> {passage.get('text', '').strip()}",
                        help="This is the exact text retrieved from the paper.",
                    )
        else:
            st.info("No evidence passages were returned for this query.")

        # Claim verification
        claim_verification = result.get("claim_verification")
        if claim_verification is not None:
            st.subheader("✅ Claim Verification")
            if not claim_verification:
                st.caption("No claims were extracted for verification.")
            else:
                _STATUS_ICONS = {
                    "supported": "✅",
                    "partially_supported": "🟡",
                    "contradicted": "❌",
                    "insufficient": "⚠️",
                }
                for item in claim_verification:
                    status = item.get("status", "insufficient")
                    icon = _STATUS_ICONS.get(status, "❓")
                    claim_text = item.get("claim", "")
                    reason = item.get("reason", "")
                    ev_ids = item.get("evidence_ids", [])
                    with st.expander(
                        f"{icon} {claim_text[:100]}{'…' if len(claim_text) > 100 else ''}",
                        expanded=False,
                    ):
                        display_status = status.replace("_", " ").title()
                        st.markdown(f"**Status:** `{display_status}`")
                        if reason:
                            st.markdown(f"**Reason:** {reason}")
                        if ev_ids:
                            st.markdown(f"**Evidence IDs:** {', '.join(ev_ids)}")

        # Retrieval rounds
        rounds = result.get("retrieval_rounds", 1)
        if rounds > 1:
            st.caption(f"ℹ️ Retrieval ran {rounds} rounds (follow-up queries triggered).")

        # Clear button
        if st.button("🗑️ Clear results", key="clear_results"):
            st.session_state.pop("researchmind_result", None)
            st.session_state.pop("_last_query_question", None)
            st.rerun()

# ===========================================================================
# TAB 2 — Upload Papers
# ===========================================================================

with tab_upload:
    st.subheader("Upload Research Papers")
    st.markdown(
        f"Upload up to **{_MAX_UPLOAD_FILES}** PDF files "
        f"(max {_MAX_PDF_SIZE_MB} MB each). "
        "Files are processed and indexed in the background."
    )

    files = st.file_uploader(
        "Select PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Maximum {_MAX_UPLOAD_FILES} PDFs, {_MAX_PDF_SIZE_MB} MB each.",
    )

    # Validate client-side before uploading
    upload_errors: list[str] = []
    if files:
        if len(files) > _MAX_UPLOAD_FILES:
            upload_errors.append(
                f"Too many files selected ({len(files)}). Maximum is {_MAX_UPLOAD_FILES}."
            )
        for f in files:
            size_mb = len(f.getvalue()) / (1024 * 1024)
            if size_mb > _MAX_PDF_SIZE_MB:
                upload_errors.append(
                    f"'{f.name}' is {size_mb:.1f} MB — exceeds the {_MAX_PDF_SIZE_MB} MB limit."
                )

    for err in upload_errors:
        st.error(f"❌ {err}")

    upload_btn = st.button(
        "⬆️ Upload and index",
        disabled=not files or bool(upload_errors),
        use_container_width=True,
    )

    if upload_btn and files and not upload_errors:
        with st.spinner("Uploading PDFs…"):
            try:
                resp = requests.post(
                    f"{api_url}/upload",
                    files=[
                        ("files", (item.name, item.getvalue(), "application/pdf")) for item in files
                    ],
                    timeout=_REQUEST_TIMEOUT_UPLOAD,
                )
                resp.raise_for_status()
                upload_state = resp.json()
                job_id = str(upload_state.get("job_id", "?"))
                # POST /upload only returns job_id/status/file_count. Fetch the
                # full job status so files/chunks_indexed/error are accurate.
                try:
                    status_resp = requests.get(
                        f"{api_url}/status/{job_id}", timeout=_REQUEST_TIMEOUT_STATUS
                    )
                    status_resp.raise_for_status()
                    upload_state = status_resp.json()
                except requests.RequestException as exc:
                    st.caption(f"Status refresh unavailable ({exc}); use Refresh status.")
                st.session_state["researchmind_upload"] = upload_state
                st.success(
                    f"✅ Upload accepted! Job ID: `{job_id}` "
                    f"({upload_state.get('file_count', len(files))} file(s)). "
                    "Processing in background — check status below."
                )
            except requests.ConnectionError:
                st.error("❌ Could not connect to the API.")
            except requests.Timeout:
                st.error("❌ Upload timed out.")
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else "?"
                detail = _error_detail(exc)
                st.error(f"❌ Upload rejected ({code}): {detail or exc}")
            except requests.RequestException as exc:
                st.error(f"❌ Upload failed: {exc}")

    # --- Job status display ---
    upload = st.session_state.get("researchmind_upload")
    if upload:
        st.divider()
        job_id = upload.get("job_id", "?")
        status = upload.get("status", "?")
        st.markdown(f"**Job ID:** `{job_id}`  &nbsp; **Status:** `{status}`")

        _STATUS_COLORS: dict[str, str] = {
            "queued": "🕐",
            "running": "⚙️",
            "done": "✅",
            "failed": "❌",
        }
        icon = _STATUS_COLORS.get(status, "❓")
        st.markdown(f"{icon} **{status.upper()}**")

        if status == "done":
            chunks = upload.get("chunks_indexed", 0)
            st.success(f"✅ Indexing complete — {chunks} chunks indexed.")
        elif status == "failed":
            err = upload.get("error") or "Unknown error."
            st.error(f"❌ Processing failed: {err}")
        elif status in ("queued", "running"):
            st.info("⚙️ Processing in progress…")

        files_list = upload.get("files", [])
        if files_list:
            with st.expander("Files in this job", expanded=False):
                for fname in files_list:
                    st.markdown(f"- `{fname}`")

        col_refresh, col_clear = st.columns(2)
        with col_refresh:
            if st.button("🔄 Refresh status", key="refresh_upload", use_container_width=True):
                try:
                    resp = requests.get(
                        f"{api_url}/status/{job_id}",
                        timeout=_REQUEST_TIMEOUT_STATUS,
                    )
                    resp.raise_for_status()
                    new_status = resp.json()
                    st.session_state["researchmind_upload"] = new_status
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"❌ Could not retrieve status: {exc}")

        with col_clear:
            if st.button("🗑️ Forget job", key="clear_upload", use_container_width=True):
                st.session_state.pop("researchmind_upload", None)
                st.rerun()
