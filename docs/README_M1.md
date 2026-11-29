# Member 1 contribution

The assignment chart identifies RRF and hybrid-ranking logic as Member 1 work.
The separate structure document assigns `hybrid.py` to Member 2; this delivery
follows your clarification and labels the new hybrid module P2 · M1. Push only
the new files listed below; do not replace existing team files.

## Files to add

| New path | Assignment | Purpose |
|---|---|---|
| `researchmind/retrieval/rrf.py` | P2 · M1 | Reciprocal rank fusion utility for BM25 and dense ranked lists |
| `researchmind/retrieval/hybrid.py` | P2 · M1 | Hybrid retriever that queries sparse+dense backends and ranks with RRF |
| `researchmind/agents/planner_agent.py` | P3 · M1 | Rule-based query plan and subquery handoff |
| `researchmind/evaluation/retrieval_eval_p4_m1.py` | P4 · M1 | Precision@K / Recall@K and BM25 / hybrid evaluation helpers |
| `tests/test_ingestion.py` | P1–P4 · M1 | Regression checks for existing ingestion plus the new Member 1 logic |
| `tests/test_hybrid.py` | P2 · M1 | Hybrid backend fusion, validation, and metadata tests |
| `docs/README_M1.md` | M1 | Ownership, usage, and test notes |

The supplied ZIP already contains `researchmind/evaluation/retrieval_eval.py`.
The new P4 module has a distinct name so it can be added without overwriting
that existing file. Existing `researchmind/io_utils.py`, ingestion, and BM25
files are reused as-is.

## Run the checks

From the project root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m researchmind.evaluation.retrieval_eval_p4_m1 --data data --k 10
```

The evaluator writes `data/evaluation/member1_results.json`, leaving the team's
existing `results.json` untouched. The current five labeled questions produce
Precision@10 = 0.10 and Recall@10 = 1.00 for the current BM25 baseline. This is
a pipeline smoke result, not a reliable estimate of retrieval quality because
the labeled set is small.

## Integration contracts

- `reciprocal_rank_fusion({"bm25": [...], "dense": [...]})` consumes results
  with a shared stable `chunk_id`. It returns fused records with
  `fusion_score` and per-source `source_ranks`.
- `HybridRetriever` in `hybrid.py` accepts the shared backend
  `search(query, k)` interface and uses RRF. It does not import Member 2's
  optional model packages directly.
- `plan_query(question).to_dict()` provides `query`, `intent`, and
  `sub_queries`. `retrieve_planned(question, retriever)` sends each subquery to
  an object implementing `retrieve(query, k)`, then fuses overlapping chunks.
- `evaluate_hybrid(data_root, hybrid_retriever)` accepts Member 2's integrated
  retriever when it implements `retrieve(query, k)` and returns paper records
  containing `arxiv_id`. It writes a separate
  `data/evaluation/member1_hybrid_results.json` report.
- `evaluate_ranker` expects judgments with `question` and
  `relevant_arxiv_ids`. It deduplicates results by paper ID, uses macro-average
  metrics across questions, defines Precision@K as relevant results divided by
  K (including unfilled slots), and defines Recall@K as relevant results
  divided by the number of known relevant papers.

## Ownership boundary

Part 1's loader, cleaner, metadata, chunking, collection, and shared I/O code
already exist in the working project and are not duplicated here. Member 2 owns
BM25 internals, embeddings, FAISS, and reranking. Member 1 provides hybrid
ranking via RRF, planner logic, and retrieval evaluation. Member 4 can wire these
components into the graph and API. The real dense-model benchmark should be run
in the full team environment after Member 2's dependencies and model are set up.

## Why these checks support correctness

The tests check known RRF scores and ordering, duplicate handling, planner
decomposition, planner-to-retriever fusion, metric definitions, report writing,
and the current ingestion output contract. A PDF extraction smoke check runs
when the sample PDF is present. Controlled fixtures make expected rankings and
metric values exact; they do not claim semantic retrieval quality.
