from __future__ import annotations

import pytest

from src.evals.metrics import (
    cosine_similarity,
    hit_at_k,
    jaccard,
    mean_pairwise_cosine,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RETRIEVED = ["a", "x", "a", "b", "y"]
RELEVANT = {"a", "b", "c"}


def test_precision_at_k() -> None:
    assert precision_at_k(RETRIEVED, RELEVANT, 1) == 1.0
    assert precision_at_k(RETRIEVED, RELEVANT, 4) == 0.75
    assert precision_at_k([], RELEVANT, 5) == 0.0
    # Fewer results than k: denominator is what was returned.
    assert precision_at_k(["a", "x"], RELEVANT, 10) == 0.5


def test_recall_counts_distinct_relevant_items() -> None:
    assert recall_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(1 / 3)
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RETRIEVED, set(), 5) == 0.0


def test_hit_and_reciprocal_rank() -> None:
    assert hit_at_k(RETRIEVED, {"b"}, 3) == 0.0
    assert hit_at_k(RETRIEVED, {"b"}, 4) == 1.0
    assert reciprocal_rank(RETRIEVED, {"b"}) == 0.25
    assert reciprocal_rank(RETRIEVED, {"z"}) == 0.0


def test_percentile_interpolates() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 5.0
    assert percentile([1.0, 2.0], 95) == pytest.approx(1.95)
    assert percentile([], 50) == 0.0
    assert percentile([7.0], 95) == 7.0


def test_cosine_and_pairwise() -> None:
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    assert mean_pairwise_cosine([[1, 0], [1, 0], [0, 1]]) == pytest.approx(1 / 3)
    assert mean_pairwise_cosine([[1, 0]]) == 1.0


def test_jaccard() -> None:
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0
