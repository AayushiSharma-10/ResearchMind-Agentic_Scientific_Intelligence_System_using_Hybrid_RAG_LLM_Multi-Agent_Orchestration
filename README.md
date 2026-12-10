
# ResearchMind

## Agentic Scientific Intelligence System Using Hybrid RAG and Multi-Agent Orchestration

ResearchMind is an extensible AI-powered research intelligence platform designed to assist researchers, students, and practitioners throughout the literature-analysis workflow. It combines academic paper retrieval, document processing, hybrid information retrieval, Retrieval-Augmented Generation (RAG), and multi-agent orchestration to make literature analysis faster, more traceable, and easier to automate.

## Problem Statement

The volume of scientific literature continues to grow rapidly across almost every discipline. A conventional literature review requires researchers to search multiple academic databases, read and analyse many papers, extract relevant information, compare methodologies and results, and manually synthesise the findings. Even focused reviews can therefore require considerable time and effort.

Existing AI research assistants can help with summarisation, question answering, study comparison, and review generation, but they also introduce important limitations:

- They commonly depend on cloud-hosted proprietary models and recurring API costs.
- Sensitive, unpublished, or proprietary research documents may need to remain within an institution or local environment.
- Internet connectivity may not always be available or appropriate.
- Generated responses can contain hallucinations or unsupported claims.
- Research workflows require factual accuracy, source traceability, and verifiable evidence.

## Proposed Solution

ResearchMind addresses these challenges by retrieving relevant evidence from scientific papers before generating a response. The system is designed to support identifiable sources and supporting citations, helping users distinguish evidence-backed findings from unsupported generated content.

The platform is model-agnostic and can support both cloud-based and locally deployed open-weight language models. Local deployment can be used for privacy, offline operation, and institutional data-control requirements, while cloud-based models can be used when development speed or additional inference capacity is more important. This avoids making the complete system dependent on one model or inference provider.

## Core Capabilities

- **Academic paper discovery:** Locate relevant scientific literature for a research question.
- **Document processing:** Ingest and prepare research papers for analysis.
- **Hybrid information retrieval:** Combine semantic and keyword-based retrieval to improve evidence discovery.
- **Evidence-grounded question answering:** Generate responses using retrieved passages from source documents.
- **Paper summarisation:** Produce focused summaries of individual studies.
- **Cross-paper comparison:** Compare methodologies, datasets, results, and limitations across studies.
- **Literature synthesis:** Combine findings into a structured overview of a research topic.
- **Research-gap identification:** Highlight underexplored questions, limitations, and opportunities for further work.
- **Evidence verification:** Check whether generated claims are supported by retrieved sources.
- **Citation generation:** Associate findings with identifiable supporting references.

## Multi-Agent Architecture

ResearchMind uses cooperating specialised agents coordinated through an agentic workflow. Each agent is responsible for a focused research task, allowing complex questions to be decomposed into smaller and more manageable operations.

Expected agents include:

1. **Paper Discovery Agent** - finds relevant papers and sources.
2. **Document Analysis Agent** - extracts and analyses information from papers.
3. **Comparison Agent** - compares studies, approaches, and outcomes.
4. **Synthesis Agent** - creates a coherent literature-based synthesis.
5. **Research Gap Agent** - identifies limitations and potential research gaps.
6. **Evidence Verification Agent** - checks claims against retrieved evidence.
7. **Citation Agent** - generates and formats supporting citations.

The modular design allows agents, retrieval components, and language models to be extended or replaced independently.

## High-Level Workflow

```text
Research question
	|
	v
Paper discovery and retrieval
	|
	v
Document processing and indexing
	|
	v
Hybrid evidence retrieval
	|
	v
Specialised agent orchestration
	|
	v
Evidence verification and citation generation
	|
	v
Grounded research response
```

## Repository Structure

The package is organized by the four implementation parts and their assigned
owners. Shared package configuration, schemas, and I/O helpers live at the
package root.

```text
researchmind/
|-- ingestion/       collection, PDF loading, cleaning, chunking, processing
|-- retrieval/       BM25, embeddings, FAISS, RRF, reranking, hybrid search
|-- llm/             model configuration, prompts, local model integration
|-- agents/          planning, retrieval, synthesis, verification, workflow
|-- api/             FastAPI backend and API schemas/services
|-- ui/              Streamlit frontend
|-- evaluation/      retrieval, generation, and benchmark evaluation
data/                corpus, indexes, and evaluation fixtures
models/              local model files (ignored by Git)
tests/               ingestion, retrieval, agents, and API tests
docs/                architecture and project documentation
```

### Ownership

| Part | Folder/files | Owner |
|---|---|---|
| P1 | `ingestion/`: collect, PDF loader, cleaner, chunker, process | M1 |
| P1 | `retrieval/bm25.py` | M2 |
| P2 | `retrieval/`: embeddings, FAISS store, reranker, hybrid | M2 |
| P2 | `retrieval/rrf.py` | M1 |
| P2 | `llm/`: model, prompts, config | M3 |
| P3 | `agents/planner_agent.py` | M1 |
| P3 | `agents/retriever_agent.py` | M2 |
| P3 | `agents/synthesis_agent.py` | M3 |
| P3 | `agents/verifier_agent.py`, `agents/graph.py` | M4 |
| P4 | `api/main.py` | M2 |
| P4 | `ui/streamlit_app.py` | M3 |
| P4 | `evaluation/retrieval_eval.py` | M1 |
| P4 | `evaluation/generation_eval.py` | M3 |
| P4 | `evaluation/benchmark.py` | M4 |
| Shared | package `config.py`, `cli.py`, `__main__.py` | M4 |
| Shared | package `schemas.py` | M3 |
| Shared | package `io_utils.py` | M1 |

## Setup and Current Pipeline

Use Python 3.10 or newer. Install dependencies from the repository root:

```powershell
python -m pip install -e ".[dev]"
```

For optional local GGUF inference, install `llama-cpp-python` using the
platform-specific instructions for your hardware. On Windows CPU with Python
3.12, use the prebuilt CPU wheel:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

For Ubuntu WSL2 with Python 3.12, install the venv support if needed, then use
a separate Linux environment so it does not conflict with a Windows `.venv`:

```bash
sudo apt update
sudo apt install -y python3.12-venv
python3 -m venv ~/.venvs/researchmind-llm-wsl
~/.venvs/researchmind-llm-wsl/bin/python -m pip install --only-binary=:all: llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

The local model is a GGUF file loaded in-process by `llama-cpp-python`. This
repository is tested with `models\qwen2.5-3b-instruct.gguf` (~1.8 GB); a
1.5B-1.7B model roughly halves CPU query time at some cost in answer quality.
Set `RESEARCHMIND_GGUF_MODEL` to the path of the `.gguf` file you downloaded.
On managed Windows devices, a `WinError 4551` while loading `llama.dll` means
application control blocked the native runtime; ask the device administrator
to approve it rather than attempting to bypass that policy.
Optional runtime settings are `RESEARCHMIND_LLM_N_CTX`,
`RESEARCHMIND_LLM_N_THREADS`, `RESEARCHMIND_LLM_N_GPU_LAYERS`,
`RESEARCHMIND_LLM_MAX_TOKENS`, `RESEARCHMIND_LLM_TEMPERATURE`,
`RESEARCHMIND_LLM_TOP_P`, `RESEARCHMIND_LLM_TOP_K`, and
`RESEARCHMIND_LLM_PRESENCE_PENALTY`.

```powershell
$env:RESEARCHMIND_GGUF_MODEL = "models\qwen2.5-3b-instruct.gguf"
$env:RESEARCHMIND_LLM_N_CTX = "4096"
$env:RESEARCHMIND_LLM_MAX_TOKENS = "512"
$env:RESEARCHMIND_LLM_N_GPU_LAYERS = "0"
```

In WSL, use the Linux path to the model, for example
`/mnt/d/reseachMind/.../models/qwen2.5-3b-instruct.gguf`, and export the same
`RESEARCHMIND_*` settings in Bash.

Shared service settings can be overridden with environment variables. Paths
such as `RESEARCHMIND_DATA_DIR`, `RESEARCHMIND_INDEX_DIR`,
`RESEARCHMIND_BM25_INDEX_PATH`, `RESEARCHMIND_FAISS_INDEX_PATH`,
`RESEARCHMIND_EMBEDDING_CACHE_PATH`, and `RESEARCHMIND_UPLOAD_DIR` resolve
relative to the project root when not absolute. Model, API, upload-limit, and
retrieval settings use the corresponding `RESEARCHMIND_*` names, including
`RESEARCHMIND_EMBEDDING_MODEL_NAME`, `RESEARCHMIND_RERANKER_MODEL_NAME`,
`RESEARCHMIND_API_HOST`, `RESEARCHMIND_API_PORT`,
`RESEARCHMIND_MAX_RETRIEVAL_ROUNDS`, and `RESEARCHMIND_MAX_SUB_QUERIES`.
Invalid integer or non-finite numeric settings fail during configuration
loading with the setting name in the error.

The graph-compatible `SynthesisAgent` consumes the query and retrieved
`passages`, then returns an `answer` and `synthesis_seconds`. It does not load
the model when retrieval returns no passages; it returns an explicit
no-evidence answer instead. Generated numeric citation labels are checked
against retrieved evidence before the answer is accepted. Claim verification
also rejects answer citations that do not refer to retrieved passages.
Claim verification distinguishes supported, partially supported, contradicted,
and insufficient claims. Partial results identify the unresolved part and can
trigger a follow-up search. Contradiction verdicts require an exact quote found
in the cited passage; without one, the claim remains insufficient rather than
being marked false.

Generation evaluation accepts a JSON list whose records contain `question`,
`reference_answer`, and generated `answer`. Optional `reference_citations` and
`available_citations` lists enable citation recall and citation precision:

```bash
python -m researchmind.evaluation.generation_eval data/evaluation/generation_examples.json --output data/evaluation/generation_report.json
```

The answer metrics are lexical token-overlap scores, not semantic or factual
judgements. Citation metrics compare labels only and do not prove that a
passage supports a claim. Citation metrics are `null` when the corresponding
annotations are not supplied.

The integrated benchmark runs the configured local pipeline for each example.
Each record needs `question`, `reference_answer`, and `relevant_arxiv_ids`;
optional `reference_citations` can be used to score citation-label recall:

```bash
python -m researchmind.evaluation.benchmark data/evaluation/benchmark_examples.json --output data/evaluation/benchmark_report.json
```

The benchmark requires a configured local GGUF model and at least one built
corpus index. It reports retrieval precision/recall at `k` and the same lexical
answer and citation-label metrics described above; these scores do not establish
semantic factuality or prove claim support.

The command-line ingestion pipeline supports:

```powershell
python -m researchmind collect --limit 300
python -m researchmind process
python -m researchmind index
python -m researchmind evaluate
```

The collector fetches papers in arXiv categories `cs.CL`, `cs.IR`, and `cs.AI`
for the configured 2020–2026 date range. Collection is capped at 300 papers by
default; `--metadata-only` skips PDF downloads. Processing and evaluation do
not download papers.

Run `index` after `process` to build the persistent BM25 and FAISS indexes from
`data/processed/chunks.jsonl`. The API loads these indexes on startup; check
`/health` and confirm both corpus index counts are non-zero before querying the
prepared dataset. Uploaded PDFs are indexed separately and are supplemental to
the persistent corpus.

Pipeline data is written to:

- `data/raw/metadata.jsonl` and `data/raw/pdf/`: collected metadata and PDFs.
- `data/processed/papers.jsonl` and `data/processed/chunks.jsonl`: extracted
  papers and overlapping text chunks.
- `data/evaluation/queries.json` and `data/evaluation/results.json`: labeled
  questions and BM25 evaluation output.

The included relevance judgments are a small smoke-test fixture based on the
pilot corpus, not a meaningful comparative retrieval benchmark. Expand and
independently review them before reporting evaluation results.

Run the API with `uvicorn researchmind.api.main:app --reload`; run the
Streamlit frontend with `streamlit run researchmind/ui/streamlit_app.py`.

On a new Windows system, install Python 3.12, clone the repository, and run
the setup helper from the repository root. It creates `.venv`, installs the
project dependencies and CPU `llama-cpp-python` wheel, saves the selected
GGUF model path locally, and builds the persistent corpus indexes if needed.
Pass `-ModelPath` when the GGUF file is not the default model in `models\`:

```powershell
.\scripts\setup-project.cmd -ModelPath "D:\models\Qwen3-7B-Q4_K_M.gguf"
```

The script does not download the GGUF model; obtain a compatible model file
separately. Indexing or first application startup may download the embedding
and reranker models. If `data\processed\chunks.jsonl` is missing, collect and
process a corpus first using `python -m researchmind collect` and
`python -m researchmind process`.

On Windows, the helper scripts start and stop the project:

```powershell
.\scripts\setup-project.cmd              # one-time environment and model setup
.\scripts\run-project.cmd             # start/reuse the API and UI, then open the UI
.\scripts\stop-project.cmd            # stop both the API and UI
.\scripts\start-backend.ps1            # detached uvicorn + /health check
.\scripts\start-frontend.ps1           # streamlit in the foreground
.\scripts\start-backend.ps1 -Restart   # replace an existing backend
.\scripts\stop-backend.ps1             # stop the whole uvicorn process tree
```

The combined launcher uses the local Qwen3 GGUF model by default. To use
dependencies installed outside `.venv`, set `RESEARCHMIND_EXTRA_PYTHONPATH`
before launching; it also detects `C:\rm-deps` when that folder exists.

Do not use `--reload` for long-running local model sessions: it leaves an
orphaned child holding port 8000 after Ctrl+C, which later starts fail with
`WinError 10048`.

Only one query can run at a time because the local model is single-instance.
A multi-agent query makes two generation passes (synthesis, then verification),
so on CPU-only hardware expect roughly 2-4 minutes per question; the API waits
up to 30 seconds for a running query before returning HTTP 503.

## Design Goals

- **Evidence grounding:** Base generated responses on retrieved passages from scientific sources.
- **Traceability:** Provide citations and source context for important claims.
- **Privacy:** Support local processing for sensitive or proprietary research material.
- **Modularity:** Keep models, agents, retrieval methods, and document-processing components replaceable.
- **Extensibility:** Provide a foundation for additional research-intelligence capabilities.
- **Practicality:** Reduce repetitive manual effort without removing the researcher from the verification process.

## Future Scope

The architecture provides a foundation for future capabilities including:

- Multimodal analysis of figures, tables, and diagrams.
- Knowledge-graph-based paper and concept exploration.
- Reproducibility and methodological-quality assessment.
- Research trend and topic evolution analysis.
- Automated research recommendations.
- Additional local and cloud inference providers.

## Project Status

ResearchMind includes ingestion, BM25 and hybrid retrieval components,
evaluation helpers, a FastAPI backend, and a Streamlit client. Local model and
agent workflow readiness depends on the configured models and installed
runtime dependencies; consult the phase notes in `docs/` for implementation
details and current limitations.
