"""Unit tests for retrieval evaluation metrics and runner."""

import unittest

from rag_eval.chunker import chunk_text
from rag_eval.metrics import (
    EvalCase,
    evaluate_retriever,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval.retriever import BM25Retriever


class TestMetricsFunctions(unittest.TestCase):
    def test_recall_at_k_deduplicates_doc_ids(self) -> None:
        # Multiple chunks from doc-a should only count doc-a once.
        retrieved = ["doc-a", "doc-a", "doc-b", "doc-c"]
        relevant = frozenset({"doc-a", "doc-c"})
        self.assertEqual(recall_at_k(retrieved, relevant, k=2), 0.5)
        self.assertEqual(recall_at_k(retrieved, relevant, k=3), 1.0)

    def test_reciprocal_rank_uses_first_unique_hit(self) -> None:
        retrieved = ["doc-x", "doc-x", "doc-b", "doc-c"]
        relevant = frozenset({"doc-b", "doc-c"})
        # After deduplicating ["doc-x", "doc-b", "doc-c"], doc-b is at rank 2.
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant, k=3), 0.5)
        self.assertEqual(reciprocal_rank(retrieved, relevant, k=1), 0.0)

    def test_invalid_metric_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            recall_at_k(["doc-a"], frozenset(), k=1)
        with self.assertRaises(ValueError):
            recall_at_k(["doc-a"], frozenset({"doc-a"}), k=0)
        with self.assertRaises(ValueError):
            reciprocal_rank(["doc-a"], frozenset(), k=1)


class TestEvaluateRetriever(unittest.TestCase):
    def test_evaluate_retriever_computes_aggregate_report(self) -> None:
        chunks = (
            chunk_text("doc-1", "FastAPI async endpoints validate requests using Pydantic schemas.")
            + chunk_text("doc-2", "BM25 scoring ranks documents by term frequency and inverse document frequency.")
            + chunk_text("doc-3", "Redis sliding window counters enforce per-user API rate limits.")
        )
        retriever = BM25Retriever(chunks)
        cases = [
            EvalCase(query="FastAPI Pydantic schemas", relevant_doc_ids=frozenset({"doc-1"})),
            EvalCase(query="API rate limits Redis", relevant_doc_ids=frozenset({"doc-3"})),
        ]

        report = evaluate_retriever(retriever, cases, k=2)
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.mean_recall_at_k, 1.0)
        self.assertEqual(report.mrr, 1.0)
        self.assertGreaterEqual(report.p95_latency_ms, 0.0)

    def test_evaluate_retriever_requires_non_empty_cases(self) -> None:
        retriever = BM25Retriever([])
        with self.assertRaises(ValueError):
            evaluate_retriever(retriever, [], k=5)


if __name__ == "__main__":
    unittest.main()
