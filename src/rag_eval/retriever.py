"""In-memory Okapi BM25 retriever over document chunks."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

from rag_eval.chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for both indexing and querying."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RetrievalHit:
    """Single ranked retrieval result."""

    chunk: Chunk
    score: float
    rank: int


class BM25Retriever:
    """Okapi BM25 retriever with non-negative smoothed IDF."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if b < 0 or b > 1:
            raise ValueError("b must satisfy 0 <= b <= 1")

        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = list(chunks)
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._postings: dict[str, list[int]] = {}

        for idx, chunk in enumerate(self._chunks):
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._postings.setdefault(term, []).append(idx)

        n = len(self._chunks)
        self._avgdl = (sum(self._doc_lengths) / n) if n > 0 else 0.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n - len(doc_indices) + 0.5) / (len(doc_indices) + 0.5))
            for term, doc_indices in self._postings.items()
        }

    @property
    def corpus_size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return up to top_k chunks ranked by BM25 score."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self._chunks:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: dict[int, float] = {}
        avgdl = self._avgdl or 1.0

        for term in query_terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_idx in self._postings[term]:
                tf = self._doc_term_freqs[doc_idx][term]
                dl = self._doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                term_score = idf * ((tf * (self.k1 + 1.0)) / denom)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + term_score

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].chunk_id),
        )[:top_k]

        return [
            RetrievalHit(chunk=self._chunks[doc_idx], score=score, rank=rank)
            for rank, (doc_idx, score) in enumerate(ranked, start=1)
        ]
