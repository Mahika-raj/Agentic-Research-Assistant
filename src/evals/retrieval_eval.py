"""Retrieval evaluation: precision@k, recall@k, hit@k, MRR and latency over a query set."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel

from src.agents.tools import SearchFn
from src.evals.datasets import RetrievalExample
from src.evals.metrics import hit_at_k, mean, percentile, precision_at_k, recall_at_k, reciprocal_rank


class RetrievalExampleResult(BaseModel):
    query: str
    kind: str
    relevant_ids: list[str]
    retrieved_ids: list[str]  # arxiv id of each retrieved chunk, in rank order
    precision: float
    recall: float
    hit: float
    reciprocal_rank: float
    latency_s: float


class RetrievalSummary(BaseModel):
    n: int
    precision_at_k: float
    recall_at_k: float
    hit_at_k: float
    mrr: float
    latency_p50_s: float
    latency_p95_s: float


class RetrievalEvalReport(BaseModel):
    k: int
    alpha: float
    overall: RetrievalSummary
    by_kind: dict[str, RetrievalSummary]
    examples: list[RetrievalExampleResult]


def _summarize(rows: Sequence[RetrievalExampleResult]) -> RetrievalSummary:
    latencies = [r.latency_s for r in rows]
    return RetrievalSummary(
        n=len(rows),
        precision_at_k=mean([r.precision for r in rows]),
        recall_at_k=mean([r.recall for r in rows]),
        hit_at_k=mean([r.hit for r in rows]),
        mrr=mean([r.reciprocal_rank for r in rows]),
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
    )


def run_retrieval_eval(
    examples: Sequence[RetrievalExample],
    search_fn: SearchFn,
    k: int = 5,
    alpha: float = 0.5,
    warmup: bool = True,
) -> RetrievalEvalReport:
    """Score ``search_fn`` on each example. Relevance is judged at the paper level."""
    if warmup and examples:
        # The first search loads the embedding model and builds BM25; keep that out of latency.
        search_fn(examples[0].query, k=k, alpha=alpha)

    rows: list[RetrievalExampleResult] = []
    for ex in examples:
        t0 = time.perf_counter()
        results = search_fn(ex.query, k=k, alpha=alpha)
        latency = time.perf_counter() - t0
        retrieved = [r.arxiv_id for r in results]
        relevant = set(ex.relevant_ids)
        rows.append(
            RetrievalExampleResult(
                query=ex.query,
                kind=ex.kind,
                relevant_ids=ex.relevant_ids,
                retrieved_ids=retrieved,
                precision=precision_at_k(retrieved, relevant, k),
                recall=recall_at_k(retrieved, relevant, k),
                hit=hit_at_k(retrieved, relevant, k),
                reciprocal_rank=reciprocal_rank(retrieved, relevant),
                latency_s=round(latency, 5),
            )
        )

    grouped: dict[str, list[RetrievalExampleResult]] = defaultdict(list)
    for r in rows:
        grouped[r.kind].append(r)

    return RetrievalEvalReport(
        k=k,
        alpha=alpha,
        overall=_summarize(rows),
        by_kind={kind: _summarize(group) for kind, group in sorted(grouped.items())},
        examples=rows,
    )


def run_alpha_sweep(
    examples: Sequence[RetrievalExample],
    search_fn: SearchFn,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    k: int = 5,
) -> list[RetrievalEvalReport]:
    """One report per alpha, so dense/sparse weighting can be compared empirically."""
    return [
        run_retrieval_eval(examples, search_fn, k=k, alpha=a, warmup=(i == 0))
        for i, a in enumerate(alphas)
    ]
