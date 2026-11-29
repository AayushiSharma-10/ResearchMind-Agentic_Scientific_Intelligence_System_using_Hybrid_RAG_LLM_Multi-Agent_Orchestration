"""Member 1 regression checks; isolated so teammates' test suite stays untouched."""

import unittest
import json
from pathlib import Path

from member1_work.member1_retrieval_evaluation import (
    evaluate_hybrid, evaluate_ranker, precision_at_k, recall_at_k,
)
from member1_work.hybrid import reciprocal_rank_fusion, validate_ranked_results
from member1_work.planner import plan_query, retrieve_planned
from researchmind.io_utils import read_jsonl
from researchmind.process import chunk_text, clean_text, extract_pdf


class MemberOneTests(unittest.TestCase):
  def test_existing_member_one_cleaner_and_chunker_contract(self) -> None:
    cleaned = clean_text("inter-\nnational\n\n\n12\nresult")
    self.assertIn("international", cleaned)
    self.assertNotIn("\n12\n", cleaned)
    self.assertEqual(chunk_text("a b c d e", chunk_size=3, overlap=1),
                     ["a b c", "c d e"])
    with self.assertRaises(ValueError):
      chunk_text("text", chunk_size=2, overlap=2)

  def test_existing_pdf_loader_extracts_a_repository_sample(self) -> None:
    pdf = Path("data/raw/pdf/2611.16986v1.pdf")
    self.assertTrue(pdf.is_file(), "expected repository sample PDF is missing")
    text = extract_pdf(pdf)
    self.assertGreater(len(text), 100)
    self.assertNotIn("\u00ad", text)


  def test_existing_processed_chunks_keep_member_one_metadata(self) -> None:
    rows = read_jsonl(Path("data/processed/chunks.jsonl"))
    self.assertTrue(rows, "processed chunk fixture is missing")
    row = rows[0]
    for field in ("chunk_id", "arxiv_id", "title", "authors", "published",
                  "categories", "chunk_index", "text"):
      self.assertIn(field, row)
    self.assertTrue(row["chunk_id"].startswith(row["arxiv_id"] + "::chunk-"))

  def test_rrf_combines_ranks_and_keeps_provenance(self) -> None:
    fused = reciprocal_rank_fusion(
        {"bm25": [{"chunk_id": "a"}, {"chunk_id": "b"}],
         "dense": [{"chunk_id": "b"}, {"chunk_id": "c"}]}, k=0
    )
    self.assertEqual([row["chunk_id"] for row in fused], ["b", "a", "c"])
    self.assertAlmostEqual(fused[0]["fusion_score"], 1 + 0.5)
    self.assertEqual(fused[0]["source_ranks"], {"bm25": 2, "dense": 1})


  def test_hybrid_retriever_runs_sparse_and_dense_backends(self) -> None:
    class FakeBackend:
      def __init__(self, rows):
        self.rows = rows
        self.calls = []

      def search(self, query, k=10):
        self.calls.append((query, k))
        return self.rows[:k]

    sparse = FakeBackend([
        {"chunk_id": "a", "arxiv_id": "paper-a", "text": "sparse"},
        {"chunk_id": "b", "arxiv_id": "paper-b", "text": "shared"},
    ])
    dense = FakeBackend([
        {"chunk_id": "b", "arxiv_id": "paper-b", "text": "shared"},
        {"chunk_id": "c", "arxiv_id": "paper-c", "text": "dense"},
    ])
    from member1_work.hybrid import HybridRetriever
    retriever = HybridRetriever(sparse, dense, candidate_k=7, rrf_k=0)
    rows = retriever.retrieve("evidence", k=3)
    self.assertEqual([row["chunk_id"] for row in rows], ["b", "a", "c"])
    self.assertEqual(rows[0]["arxiv_id"], "paper-b")
    self.assertEqual(rows[0]["source"], "hybrid")
    self.assertEqual(rows[0]["rank"], 1)
    self.assertEqual(sparse.calls, [("evidence", 7)])
    self.assertEqual(dense.calls, [("evidence", 7)])


  def test_hybrid_evaluation_writes_its_own_report(self) -> None:
    class FakeBackend:
      def __init__(self, rows):
        self.rows = rows

      def search(self, query, k=10):
        return self.rows[:k]

    # Use unittest's isolated temp folder and keep all outputs outside project data.
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      evaluation = root / "evaluation"
      evaluation.mkdir()
      (evaluation / "queries.json").write_text(json.dumps([
          {"id": "q1", "question": "question", "relevant_arxiv_ids": ["p1"]}
      ]), encoding="utf-8")
      sparse = FakeBackend([
          {"chunk_id": "c1", "arxiv_id": "p1", "text": "relevant"},
          {"chunk_id": "c2", "arxiv_id": "p2", "text": "other"},
      ])
      dense = FakeBackend([
          {"chunk_id": "c1", "arxiv_id": "p1", "text": "relevant"},
      ])
      report = evaluate_hybrid(root, sparse, dense, k=1, candidate_k=3, rrf_k=0)
      self.assertEqual(report["method"], "hybrid-rrf")
      self.assertEqual(report["metrics"]["precision@1"], 1.0)
      self.assertEqual(report["metrics"]["recall@1"], 1.0)
      self.assertTrue(Path(report["output_path"]).is_file())


  def test_rrf_deduplicates_per_source_and_checks_inputs(self) -> None:
    fused = reciprocal_rank_fusion(
        {"bm25": [{"chunk_id": "x"}, {"chunk_id": "x"}]}, k=60
    )
    self.assertAlmostEqual(fused[0]["fusion_score"], 1 / 61)
    with self.assertRaises(ValueError):
        reciprocal_rank_fusion({"bm25": [{"text": "missing ID"}]})
    with self.assertRaises(ValueError):
        reciprocal_rank_fusion({}, k=-1)


  def test_score_validation_rejects_nonfinite_values(self) -> None:
    validate_ranked_results([{"score": 1.0, "rank": 1}])
    with self.assertRaises(ValueError):
        validate_ranked_results([{"score": float("nan"), "rank": 1}])


  def test_planner_is_normalized_deduplicated_and_bounded(self) -> None:
    plan = plan_query("Compare   BM25 versus dense retrieval")
    self.assertEqual(plan.intent, "comparison")
    self.assertEqual(plan.sub_queries[0], "Compare BM25 versus dense retrieval")
    self.assertEqual(len(plan.sub_queries), 3)
    self.assertEqual(plan.to_dict()["sub_queries"], list(plan.sub_queries))
    self.assertEqual(plan.to_dict()["query"], plan.original_query)
    self.assertEqual(plan_query("A simple retrieval question").intent, "lookup")
    with self.assertRaises(ValueError):
        plan_query(" ")


  def test_planner_runs_subqueries_and_fuses_overlapping_evidence(self) -> None:
    class FakeRetriever:
      def retrieve(self, query, k=10):
        rows = {
            "Compare dense retrieval versus BM25 retrieval": ["a", "b"],
            "Compare dense retrieval": ["b", "c"],
            "BM25 retrieval": ["b", "d"],
        }[query]
        return [
            {"chunk_id": paper, "arxiv_id": f"paper-{paper}", "text": paper}
            for paper in rows[:k]
        ]

    result = retrieve_planned(
        "Compare dense retrieval versus BM25 retrieval", FakeRetriever(), k=3, rrf_k=0
    )
    self.assertEqual(result["plan"]["intent"], "comparison")
    self.assertEqual(len(result["plan"]["sub_queries"]), 3)
    self.assertEqual([row["chunk_id"] for row in result["passages"]], ["b", "a", "c"])
    self.assertEqual(result["passages"][0]["source"], "planned_hybrid")


  def test_precision_recall_have_defined_cutoff_semantics(self) -> None:
    ranked = ["p1", "p2"]
    relevant = {"p1", "p3"}
    self.assertAlmostEqual(precision_at_k(ranked, relevant, 4), 0.25)
    self.assertAlmostEqual(recall_at_k(ranked, relevant, 4), 0.5)
    self.assertEqual(precision_at_k(ranked, relevant, 0), 0.0)
    with self.assertRaises(ValueError):
        recall_at_k(ranked, set(), 3)


  def test_evaluator_deduplicates_papers_and_macro_averages(self) -> None:
    queries = [
        {"id": "q1", "question": "one", "relevant_arxiv_ids": ["p1", "p2"]},
        {"id": "q2", "question": "two", "relevant_arxiv_ids": ["p3"]},
    ]
    result = evaluate_ranker(
        queries,
        lambda q, k: ([{"arxiv_id": "p1"}, {"arxiv_id": "p1"}, {"arxiv_id": "p2"}]
                      if q == "one" else ["p4"]),
        k=2,
    )
    self.assertAlmostEqual(result["metrics"]["precision@2"], 0.5)
    self.assertAlmostEqual(result["metrics"]["recall@2"], 0.5)
    self.assertEqual(result["per_query"][0]["retrieved"], ["p1", "p2"])


if __name__ == "__main__":
    unittest.main()
