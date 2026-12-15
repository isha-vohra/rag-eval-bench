"""Unit tests for the Okapi BM25 retriever."""

import unittest

from rag_eval.chunker import chunk_text
from rag_eval.retriever import BM25Retriever, tokenize


class TestTokenizer(unittest.TestCase):
    def test_tokenize_lowercases_and_strips_punctuation(self) -> None:
        self.assertEqual(
            tokenize("FastAPI + pgvector: Sub-10ms RAG!"),
            ["fastapi", "pgvector", "sub", "10ms", "rag"],
        )


class TestBM25Retriever(unittest.TestCase):
    def setUp(self) -> None:
        chunks = (
            chunk_text("doc-pgvector", "PostgreSQL pgvector enables fast vector similarity search.")
            + chunk_text("doc-bm25", "BM25 keyword retrieval ranks sparse lexical term matches.")
            + chunk_text("doc-redis", "Redis provides low latency caching and rate limiting.")
        )
        self.retriever = BM25Retriever(chunks)

    def test_ranks_most_relevant_chunk_first(self) -> None:
        hits = self.retriever.search("vector similarity search postgres pgvector", top_k=2)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.doc_id, "doc-pgvector")
        self.assertEqual(hits[0].rank, 1)
        self.assertGreater(hits[0].score, 0.0)

    def test_empty_corpus_or_empty_query_returns_empty(self) -> None:
        self.assertEqual(self.retriever.search("   !!!  "), [])
        empty_retriever = BM25Retriever([])
        self.assertEqual(empty_retriever.corpus_size, 0)
        self.assertEqual(empty_retriever.search("vector"), [])

    def test_unknown_terms_return_empty(self) -> None:
        self.assertEqual(self.retriever.search("kubernetes helm"), [])

    def test_invalid_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BM25Retriever([], k1=0)
        with self.assertRaises(ValueError):
            BM25Retriever([], b=1.5)
        with self.assertRaises(ValueError):
            self.retriever.search("redis", top_k=0)


if __name__ == "__main__":
    unittest.main()
