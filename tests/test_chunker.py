"""Unit tests for document chunking."""

import unittest

from rag_eval.chunker import Chunk, chunk_text


class TestChunkText(unittest.TestCase):
    def test_empty_or_whitespace_returns_empty(self) -> None:
        self.assertEqual(chunk_text("doc-1", ""), [])
        self.assertEqual(chunk_text("doc-1", "   \n\t  "), [])

    def test_short_text_produces_single_chunk(self) -> None:
        chunks = chunk_text("doc-1", "Hello vector search.", chunk_size=100, overlap=10)
        self.assertEqual(
            chunks,
            [
                Chunk(
                    chunk_id="doc-1::chunk-0",
                    doc_id="doc-1",
                    index=0,
                    text="Hello vector search.",
                    char_start=0,
                    char_end=20,
                )
            ],
        )

    def test_overlapping_chunks_preserve_coverage(self) -> None:
        text = " ".join(f"word{i}" for i in range(40))
        chunks = chunk_text("doc-2", text, chunk_size=60, overlap=15)

        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.index, idx)
            self.assertEqual(chunk.chunk_id, f"doc-2::chunk-{idx}")
            self.assertLessEqual(len(chunk.text), 60)

        # Every word should appear in at least one chunk.
        combined = " ".join(c.text for c in chunks)
        for i in range(40):
            self.assertIn(f"word{i}", combined)

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("", "hello")
        with self.assertRaises(ValueError):
            chunk_text("doc-1", "hello", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("doc-1", "hello", chunk_size=10, overlap=-1)
        with self.assertRaises(ValueError):
            chunk_text("doc-1", "hello", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
