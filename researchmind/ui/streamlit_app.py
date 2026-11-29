from __future__ import annotations

import os

import requests
import streamlit as st


DEFAULT_API_URL = os.environ.get("RESEARCHMIND_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="ResearchMind")
st.title("ResearchMind")
st.caption("Ask evidence-grounded questions about your research papers.")

with st.sidebar:
    api_url = st.text_input("API URL", value=DEFAULT_API_URL).rstrip("/")
    if st.button("Check API status"):
        try:
            response = requests.get(f"{api_url}/health", timeout=10)
            response.raise_for_status()
            st.json(response.json())
        except requests.RequestException as exc:
            st.error(f"Could not reach the ResearchMind API: {exc}")

tab_query, tab_upload = st.tabs(["Ask a question", "Upload papers"])

with tab_query:
    question = st.text_area("Research question", max_chars=4000)
    mode = st.selectbox("Retrieval mode", ["hybrid", "bm25", "dense"])
    top_k = st.slider("Evidence passages", min_value=1, max_value=20, value=5)
    if st.button("Research", type="primary", disabled=not question.strip()):
        try:
            response = requests.post(
                f"{api_url}/query",
                json={"question": question, "mode": mode, "top_k": top_k},
                timeout=300,
            )
            response.raise_for_status()
            result = response.json()
            st.session_state["researchmind_result"] = result
        except requests.RequestException as exc:
            st.error(f"Query failed: {exc}")

    result = st.session_state.get("researchmind_result")
    if result:
        st.markdown(result["answer"])
        for passage in result.get("evidence", []):
            with st.expander(
                f"{passage['citation_id']} · {passage['arxiv_id']} · "
                f"score {passage['score']:.3f}"
            ):
                st.write(passage["text"])
        if result.get("claim_verification") is not None:
            st.subheader("Claim verification")
            st.json(result["claim_verification"])

with tab_upload:
    files = st.file_uploader(
        "Select PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Upload and index", disabled=not files):
        try:
            response = requests.post(
                f"{api_url}/upload",
                files=[
                    ("files", (item.name, item.getvalue(), "application/pdf"))
                    for item in files
                ],
                timeout=120,
            )
            response.raise_for_status()
            st.session_state["researchmind_upload"] = response.json()
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")

    upload = st.session_state.get("researchmind_upload")
    if upload:
        st.write(f"Job: `{upload['job_id']}`")
        if st.button("Refresh upload status"):
            try:
                response = requests.get(
                    f"{api_url}/status/{upload['job_id']}",
                    timeout=10,
                )
                response.raise_for_status()
                st.session_state["researchmind_upload"] = response.json()
                upload = response.json()
            except requests.RequestException as exc:
                st.error(f"Could not retrieve upload status: {exc}")
        st.json(upload)
