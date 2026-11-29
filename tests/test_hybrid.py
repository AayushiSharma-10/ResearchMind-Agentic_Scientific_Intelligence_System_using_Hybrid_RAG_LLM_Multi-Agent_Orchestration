"""P2 | M1 checks for hybrid ranking over injected sparse and dense backends."""

import unittest

from researchmind.retrieval.hybrid import HybridRetriever


class FakeBackend:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, k=10):
        self.calls.append((query, k))
        return self.results[:k]


class HybridRetrieverTests(unittest.TestCase):
    def test_fuses_overlapping_candidates_and_preserves_sources(self):
        sparse = FakeBackend([
            {"chunk_id": "paper-a::c0", "paper_id": "paper-a", "text": "sparse top", "score": 8.0},
            {"chunk_id": "paper-b::c0", "paper_id": "paper-b", "text": "shared passage", "score": 4.0},
        ])
        dense = FakeBackend([
            {"chunk_id": "paper-b::c0", "arxiv_id": "paper-b", "text": "shared passage", "score": 0.93},
            {"chunk_id": "paper-c::c0", "arxiv_id": "paper-c", "text": "dense passage", "score": 0.81},
        ])
        retriever = HybridRetriever(sparse, dense, candidate_k=7, rrf_k=0)

        results = retriever.retrieve("scientific evidence", k=3)

        self.assertEqual([row["chunk_id"] for row in results], ["paper-b::c0", "paper-a::c0", "paper-c::c0"])
        self.assertEqual(results[0]["arxiv_id"], "paper-b")
        self.assertEqual(results[0]["source_ranks"], {"bm25": 2, "dense": 1})
        self.assertEqual(results[0]["source_scores"], {"bm25": 4.0, "dense": 0.93})
        self.assertEqual(results[0]["score"], results[0]["fusion_score"])
        self.assertEqual(results[0]["rank"], 1)
        self.assertEqual(results[0]["source"], "hybrid")
        self.assertEqual(sparse.calls, [("scientific evidence", 7)])
        self.assertEqual(dense.calls, [("scientific evidence", 7)])

    def test_derives_stable_chunk_ids_from_legacy_metadata(self):
        sparse = FakeBackend([
            {"paper_id": "paper-a", "chunk_index": 3, "text": "passage", "score": 1.0}
        ])
        dense = FakeBackend([])
        row = HybridRetriever(sparse, dense).retrieve("question")[0]
        self.assertEqual(row["chunk_id"], "paper-a::chunk-0003")

    def test_empty_query_and_zero_k_do_not_call_backends(self):
        sparse = FakeBackend([])
        dense = FakeBackend([])
        retriever = HybridRetriever(sparse, dense)
        self.assertEqual(retriever.retrieve("  "), [])
        self.assertEqual(retriever.retrieve("query", k=0), [])
        self.assertEqual(sparse.calls, [])
        self.assertEqual(dense.calls, [])

    def test_rejects_malformed_backend_results_and_settings(self):
        with self.assertRaises(ValueError):
            HybridRetriever(FakeBackend([]), FakeBackend([]), candidate_k=0)
        with self.assertRaises(ValueError):
            HybridRetriever(FakeBackend([]), FakeBackend([]), rrf_k=-1)
        retriever = HybridRetriever(FakeBackend([{"text": "no id"}]), FakeBackend([]))
        with self.assertRaises(ValueError):
            retriever.retrieve("query")


if __name__ == "__main__":
    unittest.main()
