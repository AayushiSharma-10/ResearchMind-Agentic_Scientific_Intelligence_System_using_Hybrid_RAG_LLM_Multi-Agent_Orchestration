# Member 1 contribution

The structure document assigns RRF to Member 1 and hybrid retrieval to Member 2.
This contribution supplies the shared fusion utility and planner-side use of
hybrid retrieval without taking ownership of the hybrid backend.

## Owned modules and tests

| New path | Assignment | Purpose |
|---|---|---|
| `researchmind/retrieval/rrf.py` | P2 · M1 | Reciprocal rank fusion utility for BM25 and dense ranked lists |
| `researchmind/agents/planner_agent.py` | P3 · M1 | Rule-based query plan and subquery handoff |
| `researchmind/evaluation/retrieval_eval.py` | P4 · M1 | Precision@K / Recall@K and BM25 / hybrid evaluation helpers |
| `tests/test_ingestion.py` | P1–P4 · M1 | Regression checks for existing ingestion plus the new Member 1 logic |
| `tests/test_hybrid.py` | P2 · M2 | Hybrid backend fusion, validation, and metadata tests |
| `docs/README_M1.md` | M1 | Ownership, usage, and test notes |

## Run the checks

From the project root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m researchmind.evaluation.retrieval_eval --data data --k 10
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
- The integrated `HybridRetriever` in `hybrid.py` is Member 2's component and
  uses the shared `rrf.py` utility.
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
are shared with the package. Member 2 owns BM25, embeddings, FAISS, reranking,
and hybrid retrieval. Member 1 provides RRF, planner logic, and retrieval
evaluation. Member 4 can wire these components into the graph and API.

## Why these checks support correctness

The tests check known RRF scores and ordering, duplicate handling, planner
decomposition, planner-to-retriever fusion, metric definitions, report writing,
and the current ingestion output contract. A PDF extraction smoke check runs
when the sample PDF is present. Controlled fixtures make expected rankings and
metric values exact; they do not claim semantic retrieval quality.
