# Member 1 contribution (isolated add-on)

This folder contains only new files. It does not replace or edit any shared
`researchmind/` implementation or overwrite the team's existing evaluation
results. The existing `researchmind/process.py` already implements PDF text
loading/extraction, cleaning, metadata propagation, and chunking; the existing
`researchmind/evaluate.py` already provides a BM25 baseline and ranking metrics.
Those files are retained exactly as found in the workspace.

## Assignment coverage

| Member 1 item | Where it is handled | Ownership boundary |
|---|---|---|
| Part 1: PDF loader, cleaner, metadata, chunker | Existing `researchmind/process.py` | Existing shared implementation; no edits in this add-on |
| Part 1: BM25 evaluation | Existing `researchmind/evaluate.py`; wrapper in `member1_retrieval_evaluation.py` | Add-on reuses the baseline without changing it |
| Part 2: RRF and hybrid ranking evaluation | `hybrid.py`, `member1_retrieval_evaluation.py`, `hybrid_eval.py` | Hybrid path and real-retriever adapter implemented; deterministic integration tests pass |
| Part 3: planner and query decomposition | `planner.py` | Deterministic first-pass rules; can be replaced by an LLM planner behind the same fields |
| Part 4: Precision@K / Recall@K on small labeled set | `member1_retrieval_evaluation.py` + existing `data/evaluation/queries.json` | Uses existing five judgments, writes `member1_results.json` separately |

## Run

From the project root, using the existing environment:

```powershell
python -m member1_work --data data --k 10
python -m unittest discover -s member1_work\tests -v
```

This writes `data/evaluation/member1_results.json` and leaves the existing
`results.json` untouched. The wrapper uses the project's installed package and
processed chunks; install the project as documented in the root README if the
`researchmind` package is not importable.

To run the real sparse+dense evaluation in the full team repository, use the
Member 2 BM25/FAISS classes and explicitly select the embedding model:

```powershell
python -m member1_work.hybrid_eval --data data --embedding-model BAAI/bge-small-en-v1.5 --k 10
```

This builds the indexes in memory and writes a separate
`data/evaluation/member1_hybrid_results.json`. It requires the full ZIP project,
the Member 2 packages (`rank-bm25`, `numpy`, `faiss-cpu`, `sentence-transformers`),
and access to the selected model weights on the first run. The workspace used
to develop this add-on does not include those packages or model configuration,
so the real model-backed benchmark could not be executed in this workspace; the
adapter, fusion, and metric pipeline are covered with deterministic backend
fixtures instead. The Member 1 implementation itself is complete.

## Contracts for teammates

- `plan_query(question).to_dict()` provides `original_query`, `intent`, and
  `sub_queries`, suitable for passing to the Retriever Agent's `sub_queries` key.
- `reciprocal_rank_fusion({"bm25": [...], "dense": [...]})` expects each result
  to have the same stable `chunk_id`. It retains result fields and adds
  `fusion_score` and `source_ranks`.
- `HybridRetriever(sparse, dense).retrieve(query, k)` calls each backend for the
  configured candidate depth and returns RRF-ranked chunks with `arxiv_id`,
  `chunk_id`, `score`, `rank`, and `source="hybrid"` for the Retriever Agent.
- `retrieve_planned(question, hybrid_retriever)` sends the original query and
  deterministic facets through the retriever, then fuses overlap across facets.
- `evaluate_hybrid(data_root, sparse, dense)` writes an isolated hybrid report;
  `hybrid_eval.py` is the full-repository adapter for Member 2's real classes.
- `evaluate_ranker` expects retrieved paper IDs (or mappings with `arxiv_id`) and
  query records with `question` and `relevant_arxiv_ids`. Macro metrics are the
  unweighted mean across queries. Precision divides by K, including missing
  result slots; Recall divides by the count of known relevant papers.
- For hybrid testing, give each method the same query list, corpus snapshot,
  relevance judgments, and K via `compare_rankers`. Record corpus and judgment
  versions when reporting results.

## Remaining integration / ownership

Member 4 should wire the hybrid retriever into the graph/API/config. Member 3
owns the local LLM and grounded synthesis. The planner here is intentionally
rule-based; semantic decomposition quality and non-English/complex domain
queries need a larger expert-labeled test set before claiming production
quality. These are team integration and evaluation data improvements, not
unfinished Member 1 code deliverables.

## Why the checks support correctness

The tests assert known RRF scores/order, duplicate suppression, deterministic
planner output, metric edge cases, and exact expected scores on controlled
judgments. The real-corpus smoke run uses the project's own five labels and
BM25 implementation. That smoke run proves the adapter and report path work; it
does not prove retrieval quality because five title-adjacent questions are too
small and potentially easy. No claim of perfect relevance is made.
