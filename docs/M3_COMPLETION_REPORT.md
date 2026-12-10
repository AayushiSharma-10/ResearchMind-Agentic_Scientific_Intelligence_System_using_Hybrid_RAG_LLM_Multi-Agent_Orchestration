# M3 Completion Report — Local LLM, Synthesis, Frontend, Evaluation

Date: 2026-11-30
Owner: M3 (LLM / synthesis / frontend / generation evaluation)
Status: **complete for Parts 1-4**, with two additive cross-member patches
(approved) and measured end-to-end verification against the real local GGUF.

---

## 1. Scope delivered

| Part | Deliverable | Status |
|---|---|---|
| P1 | Shared M3 schemas and helpers (`EvidencePassage`, `CitationMapping`, `SynthesisResult`, `make_citation_id`, `build_citation_map`) | done |
| P2 | Local GGUF LLM wrapper (`researchmind/llm/`) with config, prompts, budgeting, context fitting | done |
| P3 | Synthesis agent (`researchmind/agents/synthesis_agent.py`) with citations, budgets, task routing | done |
| P4 | Streamlit frontend (`researchmind/ui/streamlit_app.py`) and generation evaluation (`researchmind/evaluation/generation_eval.py`) | done |

Nothing in M1, M2, or M4 was rewritten. Existing TypedDicts and call
signatures were left intact; M3 additions are optional fields and new
functions.

---

## 2. Files and responsibilities

| File | Role |
|---|---|
| `researchmind/schemas.py` | M3 TypedDicts plus `make_citation_id()` / `build_citation_map()`; all pre-existing schemas unchanged |
| `researchmind/llm/config.py` | `LocalLLMConfig` from environment, incl. `prompt_budget` (`RESEARCHMIND_LLM_PROMPT_BUDGET`) |
| `researchmind/llm/model.py` | `LocalLLM.generate()` with `_fit_messages_to_context()`, prompt-budget clamp, overflow retry, usage accounting |
| `researchmind/llm/prompts.py` | Task templates (`qa`, `dataset`, `methodology`, `results`, `comparative`), conciseness instruction, question-aware passage clipping, `trim_passages_to_budget()`, `format_evidence_context()` |
| `researchmind/agents/synthesis_agent.py` | Retrieves evidence from `WorkflowState`, routes to a prompt task, synthesises, maps citation labels to chunk IDs, reports timings/warnings |
| `researchmind/ui/streamlit_app.py` | Upload → poll status → ask question → answer, citations, evidence, warnings, timings |
| `researchmind/evaluation/generation_eval.py` | Citation/coverage/insufficiency metrics over `data/evaluation/generation_examples.json` |
| `docs/M3_IMPLEMENTATION.md` | Full implementation notes, contracts, runtime tuning, OpenCode/OpenAI notes |

Tests: `tests/test_schemas.py`, `tests/test_llm.py`,
`tests/test_synthesis_agent.py`, `tests/test_generation_eval.py`,
`tests/test_streamlit_app.py`, `tests/test_m3_integration.py`.

---

## 3. Verified behaviour

Full suite:

```
141 passed, 4 skipped, 2 failed
```

The two failures are the pre-existing M2 FAISS tests
(`test_save_load_round_trip_and_count_mismatch`,
`test_search_papers_deduplicates_and_empty_corpus`); they fail identically on
the untouched `faiss_store.py` and are not caused by M3.

M3-only suite:

```
61 passed, 1 skipped
```

Static gates:

- `python -m compileall -q researchmind` → OK
- `ruff check` on all touched files → all checks passed
- `ruff format --check` on all touched files → 17 files already formatted

Live end-to-end (backend on `127.0.0.1:8000`, real
`models/qwen2.5-3b-instruct.gguf`, uploaded 5-chunk PDF, `mode=hybrid`,
`top_k=5`):

```
UPLOAD 202 -> status done (5 chunks)
QUERY 200 in 168.8 s
timings: planning 0.000 s, retrieval 0.114 s, rerank 0.572 s,
         synthesis 55.501 s, verification 112.619 s
answer:
  - MNIST [1]
  - CIFAR-10 [1]
  - CNN models [1]
  - Convolutional neural networks [1]
```

Server logs confirmed the new application logging:

```
INFO researchmind.api.main: Query started: What datasets and CNN models were used in this paper?
INFO researchmind.api.main: Query completed mode=hybrid rounds=1 ... total=168.825s
```

---

## 4. Prompt and runtime tuning (why queries are now usable)

Two CPU-only problems were fixed inside M3:

1. **Budget accounting used whole chunks.** A 1,800-token budget was spent on
   one 4k-8k character PDF chunk, so the model saw a single passage. Passages
   are now clipped to `RESEARCHMIND_MAX_PASSAGE_CHARS` (default 1500) *before*
   being charged against the budget; three passages fit in the same budget.
2. **Clipping kept the wrong text.** The retained window is now chosen by
   sentence-level overlap with the user's question, so the facts asked about
   survive the cut.

Supporting changes:

- Synthesis answers are capped at five short bullets (fewer verifier claims).
- The dataset template asks for named datasets/models instead of a
  per-field `"Not reported in retrieved evidence"` placeholder, which the 3B
  model copied verbatim.
- `RESEARCHMIND_LLM_PROMPT_BUDGET` caps prompt tokens independently of `n_ctx`.
- `_fit_messages_to_context()` keeps head and tail when a prompt must be
  shortened, and retries once on a context overflow.

Recommended CPU settings:

```powershell
$env:RESEARCHMIND_LLM_N_CTX = "4096"
$env:RESEARCHMIND_LLM_MAX_TOKENS = "512"
$env:RESEARCHMIND_MAX_PASSAGE_CHARS = "1500"
```

---

## 5. Approved cross-member changes

| File | Owner | Change | Why |
|---|---|---|---|
| `researchmind/api/main.py` | M2 | `/query` waits up to `RESEARCHMIND_QUERY_LOCK_WAIT_SECONDS` (default 30) for the in-flight query and returns a clearer 503; app logging at `RESEARCHMIND_LOG_LEVEL`; additive OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions` | External tooling probed OpenAI routes (404) and users saw instant 503s while one query held the single-model lock |
| `researchmind/agents/verifier_agent.py` | M4 | Partial/invalid verification JSON degrades to `status="insufficient"` with a follow-up query instead of raising a 500 | A 3B model often returns incomplete JSON; a failed verification should not fail the whole query |

Both changes preserve existing behaviour for valid input and are covered by
tests (`tests/test_api.py`, `tests/test_verifier_agent.py`).

---

## 6. Known limitations

- Token counts are a conservative character heuristic (1 token ≈ 4 chars),
  not the GGUF tokenizer.
- The 3B model is weak: answers are short, and the verifier still marks some
  claims `insufficient`. That is the designed conservative path.
- Decoding on CPU is ~4-5 tokens/s; a query makes two generation passes, so
  expect 2-4 minutes per question on this hardware.
- Uploads are indexed in memory. Re-upload the PDF after any backend restart.
- `tests/test_faiss.py` has two pre-existing failures owned by M2.

---

## 7. How to run

```powershell
# one-time / after changing requirements
.\.venv\Scripts\python.exe -m pip install -e ".[local-llm,dev]"

# start backend (detached, survives terminal close)
.\scripts\start-backend.ps1

# start UI (separate terminal)
.\scripts\start-frontend.ps1

# replace / stop
.\scripts\start-backend.ps1 -Restart
.\scripts\stop-backend.ps1
```

Open http://localhost:8501, upload the PDF, wait for `done`, then ask a
question. `GET http://127.0.0.1:8000/health` must report
`models_loaded: true` before asking.
