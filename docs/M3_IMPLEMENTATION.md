# ResearchMind — Member 3 (M3) Implementation

This document describes the complete M3 contribution: shared schemas, local
GGUF LLM integration, evidence-context formatting, grounded synthesis, the
Streamlit frontend, and generation evaluation.

M3 works **inside the existing collaborative architecture**. It does not replace
M1 ingestion, M2 retrieval/API, or M4 orchestration/verification.

---

## 1. Ownership

| Area | Files | Status |
|---|---|---|
| P1 Shared schemas | `researchmind/schemas.py` | Implemented (backwards-compatible additions) |
| P2 Local LLM | `researchmind/llm/{config,model,prompts}.py` | Implemented |
| P3 Synthesis | `researchmind/agents/synthesis_agent.py` | Implemented |
| P4 Frontend | `researchmind/ui/streamlit_app.py` | Implemented |
| P4 Generation eval | `researchmind/evaluation/generation_eval.py` | Implemented |
| Tests | `tests/test_{schemas,llm,synthesis_agent,generation_eval,streamlit_app,m3_integration}.py` | Implemented |

M1/M2/M4 files were **not** modified by M3.

---

## 2. Integration map (actual repository contracts)

```
M1 ingestion (arxiv_id-based chunks, JSONL)
        |
        v
M3 schemas.py  (Chunk, SearchResult, EvidencePassage, CitationMapping,
                SynthesisResult, build_citation_map)
        |
        v
M2 hybrid retriever (SearchResult: chunk_id, paper_id/arxiv_id, text,
                     score, rank, source; state key: passages)
        |
        v
M3 prompts.py  (format_evidence_context, trim_passages_to_budget,
                build_evidence_messages, get_prompt_template)
        |
        v
M3 model.py    (LocalLLM — lazy GGUF chat completion)
        |
        v
M3 synthesis_agent.py  (SynthesisAgent -> answer, citations, evidence_ids,
                        insufficient_evidence, warnings, generation_status,
                        synthesis_seconds)
        |
        v
M4 verifier_agent.py + graph.py (WorkflowState)
        |
        v
M2 FastAPI (/query, /upload, /status/{job_id}, /health)
        |
        v
M3 streamlit_app.py
```

Key actual field conventions (do not change casually):

* M1 chunks use `arxiv_id`, **not** `paper_id`, and have no `doi` in the
  required fields (`chunk_id`, `arxiv_id`, `title`, `authors`, `published`,
  `categories`, `chunk_index`, `text`).
* M2 `SearchResult` extends `RetrievedChunkWithCitation` with `score`, `rank`,
  `source`; it may also carry `authors`, `published`, `chunk_index`, `doi`,
  `abs_url`, `pdf_url`, `page_start`, `page_end`.
* `page` is the flat M2 location field; `page_start`/`page_end` are the richer
  fields. Both are supported everywhere in M3.
* M4 `WorkflowState` stores the question in `query` and retrieved passages in
  `passages`; the API evidence response uses `citation_id`, `arxiv_id`,
  `chunk_id`, `page`, `section`, `text`, `score`.

---

## 3. Part 1 — Shared schemas (`schemas.py`)

All pre-existing TypedDicts (`PaperMetadata`, `ProcessedPaper`, `Chunk`,
`ChunkWithCitation`, `RetrievedChunk`, `RetrievedChunkWithCitation`,
`SearchResult`, `Evidence`, `CitedEvidence`) are preserved unchanged.

### 3.1 New record types

* **`EvidencePassage`** — structured evidence with a stable `citation_id`,
  `chunk_id`, `paper_id` (or raw `arxiv_id`), `text`, optional paper metadata,
  section/page location, and retrieval/reranker scores. All fields use
  `total=False` so raw M1/M2 dictionaries remain valid.
* **`CitationMapping`** — one citation label to its source chunk and paper.
* **`SynthesisResult`** — structured synthesis output.

### 3.2 Helpers

* `make_citation_id(index)` → `"[index]"`, canonical 1-based label.
* `build_citation_map(passages)` → `dict[str, CitationMapping]`.

`build_citation_map` deliberately accepts both M3 `EvidencePassage` dicts and
raw M1/M2 output: it falls back from `paper_id` to `arxiv_id` and from
`page_start` to the flat `page` field. Missing optional metadata is represented
as `None` / `[]` — **never fabricated**.

> Note: duplicate citation labels collapse to the last occurrence. The
> synthesis agent assigns labels itself, so this only matters for malformed
> upstream input and is covered by a test.

---

## 4. Part 2 — Local LLM (`llm/`)

### 4.1 GGUF model setup

Inference uses `llama-cpp-python` with a local GGUF file. **Q4_K_M is a
quantization format, not a filename** — no model name is hardcoded. Configure
the actual path via `RESEARCHMIND_GGUF_MODEL` (see `.env.example`). Model files
must stay outside Git (`models/` is git-ignored).

### 4.2 Configuration (`config.py`)

`LocalLLMConfig` is frozen and validated in `__post_init__`:

| Parameter | Default | Validation |
|---|---|---|
| `n_ctx` | 2048 | > 0 |
| `n_threads` | min(4, cpu_count) | > 0 |
| `n_gpu_layers` | 0 | >= -1 |
| `n_batch` | 512 | > 0 |
| `max_tokens` | 256 | 0 < value < n_ctx |
| `temperature` | 0.7 | finite, >= 0 |
| `top_p` | 0.8 | 0 < value <= 1 |
| `top_k` | 20 | > 0 |
| `presence_penalty` | 1.5 | 0 <= value <= 2 |
| `repeat_penalty` | 1.1 | 0 <= value <= 4 |
| `seed` | -1 | integer |

The baseline CPU-friendly defaults (2048 / 256 / 20 / 0.8 / 1.5) are retained
so existing tests and low-resource deployments are unaffected. Extra
parameters (`n_batch`, `repeat_penalty`, `seed`) have new defaults and are
read from `RESEARCHMIND_LLM_*` environment variables by `from_env()`.

### 4.3 Model abstraction (`model.py`)

`LocalLLM.generate(messages, *, max_tokens=None, temperature=None) -> str`:

* Lazy singleton: the GGUF model is loaded once on first `generate()` call.
* Constructor accepts an injected `model` for unit tests (no GGUF required).
* Validates messages, `max_tokens`, and `temperature` before inference.
* `n_ctx`, `n_threads`, `n_gpu_layers`, `n_batch`, `seed` are passed to
  `Llama(...)` at load time; sampling params are passed to
  `create_chat_completion(...)`.
* Clear errors: missing file → `FileNotFoundError`; missing dependency →
  `ImportError`; malformed/empty response → `ValueError`; wrong response
  type → `TypeError`. No fake responses are ever substituted.

### 4.4 Evidence-context formatting (`prompts.py`)

`format_evidence_context(passages)` renders each passage as:

```
[1] (paper: arxiv-123 | chunk: ... | title: ... | authors: ... | section: ... | pages: 3-4 | score: 0.912)
Exact retrieved text...
```

It preserves the caller's citation label, or derives one from `citation_number`
or position. Retrieved PDF text is inserted **verbatim as evidence**, never as
instructions.

`build_evidence_messages(question, passages, *, task="qa", token_budget=None)`
builds the system/user message pair. Prompt templates are selected by
`get_prompt_template(task)`: `qa`, `summarization`, `methodology`, `dataset`,
`results`, `comparative`, `limitations`, `gaps`. Unknown tasks fall back to the
QA prompt with a warning.

### 4.5 Token budgeting

`estimate_tokens(text)` uses a conservative `1 token ≈ 4 characters` heuristic
(a compatible tokenizer can replace it later without changing callers).

`trim_passages_to_budget(passages, *, token_budget, system_prompt, question)`
returns `(kept, omitted_warnings)`. It accounts for system prompt, question,
per-passage text + metadata overhead, and 256 tokens of chat scaffolding. It
keeps the highest-ranked passages (input order), never splits a passage, and
records an explicit warning for each omitted passage. `build_evidence_messages`
appends those warnings to the user message, so omission is never silent.

---

## 5. Part 3 — Synthesis agent (`agents/synthesis_agent.py`)

### 5.1 Pipeline

```
state["query"] + state["passages"]
        |
        v
validate passages (skip empty/non-mapping, record warnings)
        |
        v
assign stable citation IDs ([1], [2], ...)
        |
        v
cap context with trim_passages_to_budget(state["token_budget"]
   or RESEARCHMIND_LLM_TOKEN_BUDGET or 1800)
        |
        v
detect task (plan.task_type -> plan.intent -> keyword heuristic)
        |
        v
build_evidence_messages -> LocalLLM.generate()
        |
        v
validate answer -> build_citation_map -> structured result
```

### 5.2 Input compatibility

* Question keys accepted, in order: `query`, `user_query`, `question`. M4 uses
  `query`, which is the primary contract.
* `passages` must be a sequence. M4's graph writes retrieved evidence there.
* Optional `plan` mapping may provide `task_type` (forward compatibility) or the
  **actual M1 planner `intent`** (`lookup`, `comparison`, `multi_aspect`), which
  is mapped to `qa`, `comparative`, and `qa` respectively. Otherwise the keyword
  heuristic runs.
* Optional `token_budget` key overrides the default; in production it is
  unreachable through M4's `WorkflowState`/M2's `QueryRequest`, so the
  `RESEARCHMIND_LLM_TOKEN_BUDGET` environment variable (default 1800 estimated
  tokens) is the supported configuration path.

### 5.3 Output (state update)

The agent always returns a dict safe to merge into LangGraph state:

```json
{
  "answer": "... with inline [C1] citations ...",
  "citations": {"[1]": {"chunk_id": "...", "paper_id": "...", ...}},
  "evidence_ids": ["chunk-1", "chunk-2"],
  "insufficient_evidence": false,
  "warnings": [],
  "generation_status": "success",
  "synthesis_seconds": 0.31
}
```

`generation_status` is one of `success`, `no_evidence`, `error`. Empty evidence
returns the explicit `_NO_EVIDENCE_ANSWER` string and never calls the LLM. LLM
exceptions are caught and returned as an `error` result rather than crashing
the graph.

**Important integration caveat:** LangGraph builds its state channels from
`WorkflowState` (`researchmind/agents/graph.py:46-70`) and filters node updates
to declared keys. Only `answer` and `synthesis_seconds` are consumed from this
update by the real graph. The additional keys (`citations`, `evidence_ids`,
`insufficient_evidence`, `warnings`, `generation_status`) are valuable when the
agent is called directly, but are **not propagated** by the current M4 graph or
exposed by M2's `QueryResponse`. Citation traceability to the frontend is
nevertheless preserved through `evidence`: M2's retriever already assigns
`citation_id` to each passage, and `run_pipeline` returns those passages as
`evidence` with `citation_id`, `chunk_id`, `arxiv_id`, `page`, `section`, `text`,
`score`. Exposing the full M3 structured result would require a coordinated
M4/M2 change (see §10).

### 5.4 Grounding rules

System prompts instruct the model to cite factual claims, reproduce numbers
exactly, write "Not reported in retrieved evidence" for missing fields, and
distinguish reported results from interpretation. Citation IDs in the answer
are traceable to real chunks through `citations`. Claim-level support remains
M4's verifier responsibility.

---

## 6. Part 4 — Streamlit frontend (`ui/streamlit_app.py`)

The UI communicates **only** through the M2 FastAPI backend
(`RESEARCHMIND_API_URL`, default `http://127.0.0.1:8000`). It does not reimplement
ingestion, retrieval, or generation.

Workflow:

1. **Sidebar** — API URL, `/health` check. Distinguishes API reachability from
   model/index readiness (`models_loaded`, `indexes`).
2. **Ask a Question tab** — multiline question, retrieval mode (`hybrid`,
   `bm25`, `dense`), `top_k`, `POST /query`, answer rendering, timings,
   insufficient-evidence warning, citation/evidence expanders, claim
   verification results, and a clear-results button.
3. **Upload Papers tab** — multi-PDF upload, client-side size/count validation,
   `POST /upload`, job status via `GET /status/{job_id}` (uploaded / queued /
   running / done / failed are shown only when actually returned).

Reliability: connection/timeout/HTTP/JSON errors produce explicit messages;
session state prevents duplicate submissions and repeated uploads. Tested with
`streamlit.testing.v1.AppTest` and mocked HTTP responses.

---

## 7. Part 4 — Generation evaluation (`evaluation/generation_eval.py`)

Deterministic metrics (no LLM calls):

* Answer relevance — token-level precision/recall/F1 vs. reference.
* Citation validity — every cited ID must exist in `available_citations`.
* Citation precision/recall — against `reference_citations`.
* Evidence faithfulness — fraction of answer tokens present in evidence
  (a lexical heuristic, explicitly **not** factual ground truth).
* Unsupported claims — count of sentences with no inline citation (heuristic).
* Completeness — non-empty answer, evidence present, insufficient-evidence
  acknowledgement.

Input: a JSON list of records with required `question`, `reference_answer`,
`answer` and optional `id`, `reference_citations`, `available_citations`,
`evidence_passages`, `insufficient_evidence`. `evidence_passages` accepts either
plain strings or M2 `EvidenceResponse`-shaped dicts (`{"text": ..., ...}`), so
pipeline evidence can be scored directly.

CLI:

```powershell
python -m researchmind.evaluation.generation_eval examples.json --output report.json
```

---

## 8. Testing

```powershell
& ".venv\Scripts\python.exe" -m pytest -q
```

M3-specific:

```powershell
& ".venv\Scripts\python.exe" -m pytest -q tests/test_schemas.py tests/test_llm.py tests/test_synthesis_agent.py tests/test_generation_eval.py tests/test_streamlit_app.py tests/test_m3_integration.py
```

A representative evaluation dataset is provided at
`data/evaluation/generation_examples.json` (single-paper, comparative,
methodology, dataset, numerical, insufficient-evidence, conflicting-findings,
and citation-error cases). Existing historical evaluation results are untouched.

All ordinary tests use mocks; no GGUF download is required. An optional manual
smoke test can be run by pointing `RESEARCHMIND_GGUF_MODEL` at a real Q4_K_M
file and calling `LocalLLM.generate(...)` directly.

### Known pre-existing failures (not M3)

`tests/test_faiss.py::test_save_load_round_trip_and_count_mismatch` and
`tests/test_faiss.py::test_search_papers_deduplicates_and_empty_corpus` fail on
the untouched M2 FAISS module (`faiss_store.py`) both before and after M3
changes. They are owned by M2.

---

## 9. Known limitations / future work

* Token counting is a conservative character heuristic; swap in a GGUF-native
  tokenizer for exact budgeting.
* Citation correctness is traceability (ID → chunk), not claim-level entailment;
  claim verification is M4's verifier.
* The frontend requires the M2 API to be running; it cannot fall back to direct
  in-process inference.
* `llama-cpp-python` is an optional dependency (`local-llm` extra); install a
  wheel matching your platform before real inference.
* No cloud provider is configured; local GGUF remains the only generation
  backend, as in the baseline.

---

## 10. Integration status and cross-member proposals

M3 resolved every integration issue that could be fixed inside its own files:

| Issue | M3 resolution |
|---|---|
| `token_budget` unreachable through graph/API | `RESEARCHMIND_LLM_TOKEN_BUDGET` env override (documented in `.env.example`) |
| M1 planner emits `intent`, not `task_type` | Map `lookup`/`comparison`/`multi_aspect` to prompt tasks |
| Benchmark does not emit evidence text | `evidence_passages` now accepts M2 evidence dicts |
| Upload accept payload lacks status details | UI immediately calls `GET /status/{job_id}` after `POST /upload` |

Remaining items require approval from the owning member; **M3 did not modify
these files**:

1. **M4 `researchmind/agents/graph.py`** — add `citations: dict`,
   `evidence_ids: list[str]`, `insufficient_evidence: bool`, `warnings: list[str]`,
   `generation_status: str` to `WorkflowState` (lines 46-70) and forward them in
   `run_pipeline` (lines 380-395) if the full structured synthesis result should
   be exposed. Without this, LangGraph filters those keys out; citation
   traceability to the UI still works via `evidence`.
2. **M2 `researchmind/api/models.py` / `main.py`** — add optional fields to
   `QueryResponse` for the M3 structured result if item 1 is accepted.
3. **M4 `researchmind/evaluation/benchmark.py`** — forward the pipeline's
   evidence passages into generation examples so `evidence_faithfulness` is not
   always `None` (lines 127-136). M3's evaluator already accepts that shape.

---

## 11. Runtime robustness fixes (approved cross-member patch)

End-to-end testing with a real 3B GGUF model and an uploaded PDF exposed two
runtime failures that unit tests with fake models could not catch:

1. **`LocalLLM.generate()` (M3-owned)** now fits every prompt into
   `n_ctx - max_tokens - 128` tokens using the model tokenizer (or the
   character heuristic fallback). It preserves the head and tail of overlong
   messages and retries once with a smaller budget if llama.cpp still reports
   a context overflow. This protects M4's verifier, which passes all evidence
   passages without budgeting. Previously a 10-passage query produced
   `ValueError: Requested tokens (8470) exceed context window of 2048` → HTTP 500.
2. **`researchmind/agents/verifier_agent.py` (M4-owned, patched with explicit
   owner approval)** now degrades gracefully when a small local model returns
   incomplete, duplicate, or invalid verification JSON. Unmatched claims are
   recorded as `insufficient` with a follow-up query instead of raising a 500.
   Interfaces and the happy-path output shape are unchanged.

Recommended runtime overrides for real GGUF inference (defaults remain the
CPU-friendly `n_ctx=2048`, `max_tokens=256`):

```powershell
$env:RESEARCHMIND_GGUF_MODEL = "models\qwen2.5-3b-instruct.gguf"
$env:RESEARCHMIND_LLM_N_CTX = "8192"
$env:RESEARCHMIND_LLM_MAX_TOKENS = "1024"
```

Set them **before starting the API**, then restart Streamlit. Note that a small
3B model still produces weak answers and may return partial verification JSON;
the system now reports those claims as insufficient instead of failing.

---

## 12. OpenAI-compatible endpoints

Some local tooling (IDE AI extensions, OpenAI SDK clients) probes the standard
OpenAI routes. The API now answers them instead of returning 404:

| Route | Behaviour |
|---|---|
| `GET /v1/models` | Returns the configured GGUF stem (e.g. `qwen2.5-3b-instruct`) or `researchmind-local` when no model is configured. |
| `POST /v1/chat/completions` | Accepts OpenAI-style `messages`, `max_tokens`, `temperature`; runs the same local `LocalLLM` and returns an OpenAI-shaped completion with usage estimates. |

These routes are **additive**; the ResearchMind UI still uses `/health`,
`/upload`, `/status/{job_id}`, and `/query`. The local model is loaded
in-process, so no separate model server is needed. If the model is not
configured, `/v1/chat/completions` returns a 503 with an OpenAI-style error
object rather than a 500.

---

## 13. Keeping queries fast and the backend up

Three runtime problems were observed with a real PDF and the 3B GGUF model:

1. **Queries took many minutes.** Each PDF chunk is 4,000-8,000 characters and
   the verifier formats all passages without budgeting, so a single prompt could
   reach ~7,000 tokens. Prompt evaluation on CPU dominated the runtime.
2. **Following attempts returned `503 Query service is busy`.** The API allows
   one query at a time (`ApiServices.query_lock`). When a client refreshed
   mid-query, the server kept generating in a worker thread and held the lock,
   so every retry failed instantly.
3. **A second `uvicorn` start failed with `WinError 10048`** and printed
   `Application shutdown complete`, which looks like the backend crashing but
   is only the duplicate instance rolling back.

Fixes:

| Area | Change |
|---|---|
| `llm/prompts.py` (M3) | `trim_passages_to_budget()` now clips each passage to `RESEARCHMIND_MAX_PASSAGE_CHARS` (default 1500) **before** charging it against the token budget. Whole 6k-character chunks used to consume the entire budget, so only one passage was ever kept. |
| `llm/prompts.py` (M3) | `format_evidence_context()` applies the same clip and, when the question is known, keeps the sentence window that best matches it instead of only the passage head. |
| `llm/prompts.py` (M3) | The synthesis system prompt asks for at most five short bullet points, and the dataset template asks for named datasets/models instead of per-field `Not reported...` placeholders. Fewer claims means a shorter verifier prompt; a name-focused template stops the model from answering "Not reported in retrieved evidence" when the evidence does name datasets. |
| `llm/config.py`, `llm/model.py` (M3) | New `RESEARCHMIND_LLM_PROMPT_BUDGET` (default 0 = derive from `n_ctx`). An explicit value caps prompt tokens regardless of `n_ctx`. |
| `api/main.py` (M2, additive) | `/query` now waits up to `RESEARCHMIND_QUERY_LOCK_WAIT_SECONDS` (default 30) for the running query instead of failing immediately, and returns a clearer 503 message when the wait expires. Application logs (query start/finish, timings) are written at `RESEARCHMIND_LOG_LEVEL` (default INFO). |
| `scripts/*.ps1` | `start-backend.ps1` starts uvicorn **detached** (survives terminal close), refuses to start a duplicate, and waits for `/health`. `stop-backend.ps1` kills every `uvicorn researchmind.api.main:app` process, including `--reload` orphans. `start-frontend.ps1` checks the backend before launching Streamlit. |

Measured on a 6-core Ryzen 7 7445HS (12 threads, 15 GB RAM, CPU-only,
`qwen2.5-3b-instruct` Q4_K_M):

| Stage | Before | After |
|---|---|---|
| Synthesis | ~52 s | ~22-56 s |
| Verification | ~259 s | ~113-162 s |
| Total query | ~313 s | ~165-190 s |
| Passages kept per 1,800-token budget | 1 | 3 |

Timings vary with memory pressure on the 15 GB machine; the median of three
live runs was ~169 s. The last row is the quality fix: three relevant excerpts
reach the model where one whole chunk used to. The live HTTP answer for
"What datasets and CNN models were used in this paper?" went from five copies
of `Not reported in retrieved evidence` to:

```
- MNIST [1]
- CIFAR-10 [1]
- CNN models [1]
- Convolutional neural networks [1]
```

Decoding is the limit: this model produces roughly 4-5 tokens/second on pure
CPU, and verification is a second full generation pass. On lower-spec hardware
(or under memory pressure) expect minutes per query; a 1.5B-1.7B GGUF roughly
halves the time at some cost in answer quality.

Recommended settings for CPU-only use:

```powershell
$env:RESEARCHMIND_LLM_N_CTX = "4096"
$env:RESEARCHMIND_LLM_MAX_TOKENS = "512"
$env:RESEARCHMIND_MAX_PASSAGE_CHARS = "1500"
```

Uploads are indexed **in memory**, so re-upload the PDF after every backend
restart before asking a question.
