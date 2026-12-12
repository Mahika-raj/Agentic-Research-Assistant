from __future__ import annotations

import pytest

from src.evals.datasets import RetrievalExample
from src.evals.retrieval_eval import run_alpha_sweep, run_retrieval_eval
from src.rag.search import SearchResult


def _hit(arxiv_id: str) -> SearchResult:
    return SearchResult(
        chunk_id=f"{arxiv_id}_0", arxiv_id=arxiv_id, text="t", section=None,
        score=1.0, dense_score=1.0, sparse_score=1.0,
    )


RANKINGS: dict[str, list[str]] = {
    "q1": ["p1", "p1", "p2"],  # relevant at rank 1
    "q2": ["p3", "p2", "p2"],  # relevant at rank 2
    "q3": ["p3", "p3", "p3"],  # miss
}

EXAMPLES = [
    RetrievalExample(query="q1", relevant_ids=["p1"], kind="title"),
    RetrievalExample(query="q2", relevant_ids=["p2"], kind="title"),
    RetrievalExample(query="q3", relevant_ids=["p1"], kind="abstract_sentence"),
]


def fake_search(query: str, k: int = 5, alpha: float = 0.5) -> list[SearchResult]:
    return [_hit(a) for a in RANKINGS[query][:k]]


def test_retrieval_eval_aggregates() -> None:
    report = run_retrieval_eval(EXAMPLES, fake_search, k=3, alpha=0.5)

    assert report.k == 3 and report.alpha == 0.5
    assert report.overall.n == 3
    assert report.overall.hit_at_k == pytest.approx(2 / 3)
    assert report.overall.mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert report.overall.precision_at_k == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert set(report.by_kind) == {"title", "abstract_sentence"}
    assert report.by_kind["title"].hit_at_k == 1.0
    assert report.by_kind["abstract_sentence"].hit_at_k == 0.0
    assert report.examples[1].retrieved_ids == ["p3", "p2", "p2"]


def test_warmup_call_is_not_scored() -> None:
    calls: list[str] = []

    def counting(query: str, k: int = 5, alpha: float = 0.5) -> list[SearchResult]:
        calls.append(query)
        return fake_search(query, k, alpha)

    report = run_retrieval_eval(EXAMPLES, counting, k=3)
    assert len(calls) == len(EXAMPLES) + 1
    assert report.overall.n == len(EXAMPLES)


def test_alpha_sweep_passes_alpha_through() -> None:
    seen: list[float] = []

    def recording(query: str, k: int = 5, alpha: float = 0.5) -> list[SearchResult]:
        seen.append(alpha)
        return fake_search(query, k, alpha)

    reports = run_alpha_sweep(EXAMPLES, recording, alphas=(0.0, 1.0), k=3)
    assert [r.alpha for r in reports] == [0.0, 1.0]
    assert set(seen) == {0.0, 1.0}


def test_empty_examples() -> None:
    report = run_retrieval_eval([], fake_search)
    assert report.overall.n == 0 and report.overall.mrr == 0.0
