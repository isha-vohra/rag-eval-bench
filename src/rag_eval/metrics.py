"""Retrieval evaluation metrics and benchmark runner."""

from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass
import math
import time

from rag_eval.retriever import BM25Retriever


@dataclass(frozen=True)
class EvalCase:
    """Single query and its set of ground-truth relevant document IDs."""

    query: str
    relevant_doc_ids: frozenset[str]


@dataclass(frozen=True)
class CaseResult:
    """Evaluation output for one query."""

    query: str
    retrieved_doc_ids: tuple[str, ...]
    recall_at_k: float
    reciprocal_rank: float
    latency_ms: float


@dataclass(frozen=True)
class EvalReport:
    """Aggregate evaluation metrics across a benchmark suite."""

    k: int
    total_cases: int
    mean_recall_at_k: float
    mrr: float
    p95_latency_ms: float
    results: tuple[CaseResult, ...]


def _unique_top_k(retrieved_doc_ids: Sequence[str], k: int) -> list[str]:
    """Deduplicate retrieved document IDs while preserving rank order."""
    if k <= 0:
        raise ValueError("k must be positive")
    seen: set[str] = set()
    unique: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
            if len(unique) == k:
                break
    return unique


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: AbstractSet[str],
    k: int,
) -> float:
    """Compute Recall@K over deduplicated top-k retrieved document IDs."""
    if not relevant_doc_ids:
        raise ValueError("relevant_doc_ids must not be empty")
    top_k = _unique_top_k(retrieved_doc_ids, k)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: AbstractSet[str],
    k: int,
) -> float:
    """Compute Reciprocal Rank@K (1/rank of the first relevant document, or 0.0)."""
    if not relevant_doc_ids:
        raise ValueError("relevant_doc_ids must not be empty")
    top_k = _unique_top_k(retrieved_doc_ids, k)
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever: BM25Retriever,
    cases: Sequence[EvalCase],
    k: int = 5,
    chunk_fetch_multiplier: int = 3,
) -> EvalReport:
    """Run all evaluation cases against a retriever and aggregate metrics.

    Fetches `k * chunk_fetch_multiplier` chunks per query so deduplicating by doc_id
    can still surface up to `k` distinct documents when a document has multiple chunks.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if chunk_fetch_multiplier <= 0:
        raise ValueError("chunk_fetch_multiplier must be positive")
    if not cases:
        raise ValueError("cases must not be empty")

    results: list[CaseResult] = []
    for case in cases:
        t0 = time.perf_counter()
        hits = retriever.search(case.query, top_k=k * chunk_fetch_multiplier)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        doc_ids = tuple(_unique_top_k([h.chunk.doc_id for h in hits], k))
        rec = recall_at_k(doc_ids, case.relevant_doc_ids, k=k)
        rr = reciprocal_rank(doc_ids, case.relevant_doc_ids, k=k)
        results.append(
            CaseResult(
                query=case.query,
                retrieved_doc_ids=doc_ids,
                recall_at_k=rec,
                reciprocal_rank=rr,
                latency_ms=latency_ms,
            )
        )

    n = len(results)
    mean_recall = sum(r.recall_at_k for r in results) / n
    mrr = sum(r.reciprocal_rank for r in results) / n
    sorted_latencies = sorted(r.latency_ms for r in results)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))

    return EvalReport(
        k=k,
        total_cases=n,
        mean_recall_at_k=mean_recall,
        mrr=mrr,
        p95_latency_ms=sorted_latencies[p95_idx],
        results=tuple(results),
    )
