from __future__ import annotations

import warnings
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

import src.rag.search as search_mod
from src.rag.search import SearchResult, search

# ---------------------------------------------------------------------------
# Fixture corpus — 6 fake chunks
# ---------------------------------------------------------------------------

FAKE_CHUNKS: list[dict[str, Any]] = [
    {
        "chunk_id": "p1_0",
        "arxiv_id": "1001.0001",
        "text": "attention mechanism transformer model architecture",
        "section": "Abstract",
        "position": 0,
        "title": "Attention Paper",
    },
    {
        "chunk_id": "p1_1",
        "arxiv_id": "1001.0001",
        "text": "self attention multi head transformer encoder decoder",
        "section": "Methods",
        "position": 1,
        "title": "Attention Paper",
    },
    {
        "chunk_id": "p2_0",
        "arxiv_id": "1002.0002",
        "text": "convolutional neural network image classification pooling",
        "section": "Abstract",
        "position": 0,
        "title": "CNN Paper",
    },
    {
        "chunk_id": "p2_1",
        "arxiv_id": "1002.0002",
        "text": "convolution filter stride feature map extraction",
        "section": "Methods",
        "position": 1,
        "title": "CNN Paper",
    },
    {
        "chunk_id": "p3_0",
        "arxiv_id": "1003.0003",
        "text": "recurrent network sequence modeling long short term memory",
        "section": "Abstract",
        "position": 0,
        "title": "RNN Paper",
    },
    {
        "chunk_id": "p3_1",
        "arxiv_id": "1003.0003",
        "text": "gradient descent optimization learning rate schedule",
        "section": "Methods",
        "position": 1,
        "title": "RNN Paper",
    },
]

# Dense scores assigned to each chunk by the mock Qdrant client.
# Deliberately different from BM25 order so we can distinguish alpha=1 vs alpha=0.
DENSE_SCORES: dict[str, float] = {
    "p1_0": 0.90,
    "p1_1": 0.80,
    "p2_0": 0.60,
    "p2_1": 0.40,
    "p3_0": 0.20,
    "p3_1": 0.10,
}


def _scored_point(chunk: dict[str, Any], score: float) -> MagicMock:
    pt = MagicMock()
    pt.score = score
    pt.payload = chunk
    return pt


def _query_response(chunks: list[dict[str, Any]], scores: dict[str, float]) -> MagicMock:
    resp = MagicMock()
    resp.points = [_scored_point(c, scores[c["chunk_id"]]) for c in chunks]
    return resp


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate module-level caches between tests."""
    monkeypatch.setattr(search_mod, "_embedding_model", None)
    monkeypatch.setattr(search_mod, "_bm25_index", None)
    monkeypatch.setattr(search_mod, "_bm25_chunks", None)


@pytest.fixture
def mock_client() -> MagicMock:
    client = MagicMock()
    client.query_points.return_value = _query_response(FAKE_CHUNKS, DENSE_SCORES)
    return client


@pytest.fixture
def mock_model() -> MagicMock:
    model = MagicMock()
    model.embed.side_effect = lambda texts: iter([np.zeros(384)] * len(texts))
    return model


@pytest.fixture
def bm25_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-build BM25 from FAKE_CHUNKS and inject into module globals."""
    tokenized = [c["text"].lower().split() for c in FAKE_CHUNKS]
    monkeypatch.setattr(search_mod, "_bm25_index", BM25Okapi(tokenized))
    monkeypatch.setattr(search_mod, "_bm25_chunks", list(FAKE_CHUNKS))


@pytest.fixture
def patch_deps(
    monkeypatch: pytest.MonkeyPatch,
    mock_client: MagicMock,
    mock_model: MagicMock,
    bm25_fixture: None,
) -> None:
    monkeypatch.setattr(search_mod, "_get_client", lambda: mock_client)
    monkeypatch.setattr(search_mod, "_get_embedding_model", lambda: mock_model)


# ---------------------------------------------------------------------------
# Dense-only ordering (alpha=1.0)
# ---------------------------------------------------------------------------

def test_dense_only_ordering(patch_deps: None) -> None:
    results = search("attention transformer", k=6, alpha=1.0)

    assert len(results) == 6
    # When alpha=1, combined = dense_norm, so order must follow dense scores.
    chunk_ids = [r.chunk_id for r in results]
    expected_order = sorted(DENSE_SCORES, key=DENSE_SCORES.__getitem__, reverse=True)
    assert chunk_ids == expected_order


def test_dense_only_scores_in_unit_interval(patch_deps: None) -> None:
    results = search("attention transformer", k=6, alpha=1.0)
    for r in results:
        assert 0.0 <= r.score <= 1.0


# ---------------------------------------------------------------------------
# Sparse-only ordering (alpha=0.0)
# ---------------------------------------------------------------------------

def test_sparse_only_top_results_are_attention_chunks(patch_deps: None) -> None:
    # Both attention chunks contain "attention" and "transformer" → highest BM25
    results = search("attention transformer", k=6, alpha=0.0)
    top_arxiv_ids = {r.arxiv_id for r in results[:2]}
    assert top_arxiv_ids == {"1001.0001"}


def test_sparse_only_scores_descending(patch_deps: None) -> None:
    results = search("attention transformer", k=6, alpha=0.0)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Hybrid combination (alpha=0.5)
# ---------------------------------------------------------------------------

def test_hybrid_returns_results(patch_deps: None) -> None:
    results = search("attention transformer", k=5, alpha=0.5)
    assert len(results) == 5
    for r in results:
        assert isinstance(r, SearchResult)
        assert 0.0 <= r.score <= 1.0


def test_hybrid_scores_descending(patch_deps: None) -> None:
    results = search("attention transformer", k=6, alpha=0.5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_result_fields_populated(patch_deps: None) -> None:
    results = search("attention transformer", k=1, alpha=0.5)
    r = results[0]
    assert r.chunk_id
    assert r.arxiv_id
    assert r.text
    assert isinstance(r.dense_score, float)
    assert isinstance(r.sparse_score, float)


# ---------------------------------------------------------------------------
# Top-k limiting
# ---------------------------------------------------------------------------

def test_topk_limits_results(patch_deps: None) -> None:
    for k in (1, 3, 6):
        results = search("attention", k=k, alpha=0.5)
        assert len(results) <= k


def test_topk_larger_than_corpus_returns_all(patch_deps: None) -> None:
    results = search("attention", k=100, alpha=0.5)
    assert len(results) == len(FAKE_CHUNKS)


# ---------------------------------------------------------------------------
# Reranker — currently a no-op
# ---------------------------------------------------------------------------

def test_rerank_emits_warning(patch_deps: None) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = search("attention transformer", k=3, rerank=True)
    assert any(issubclass(w.category, UserWarning) for w in caught)
    # Results are still returned (hybrid fallback)
    assert len(results) == 3


def test_rerank_false_no_warning(patch_deps: None) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search("attention transformer", k=3, rerank=False)
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert not user_warnings


# ---------------------------------------------------------------------------
# BM25 lazy build (scroll is called when cache is cold)
# ---------------------------------------------------------------------------

def test_bm25_built_lazily_when_cache_empty(
    monkeypatch: pytest.MonkeyPatch,
    mock_client: MagicMock,
    mock_model: MagicMock,
) -> None:
    """_build_bm25 is called on first search when _bm25_index is None."""
    # Scroll returns all fake chunks in one page
    def _fake_scroll(**kwargs: Any):
        records = [MagicMock(payload=c) for c in FAKE_CHUNKS]
        return records, None  # None next_offset → single page

    mock_client.scroll.side_effect = _fake_scroll
    monkeypatch.setattr(search_mod, "_get_client", lambda: mock_client)
    monkeypatch.setattr(search_mod, "_get_embedding_model", lambda: mock_model)
    # _bm25_index is None (reset by autouse fixture)

    results = search("attention transformer", k=3, alpha=0.5)

    mock_client.scroll.assert_called()
    assert len(results) <= 3


# ---------------------------------------------------------------------------
# Paper filter (used by the verifier)
# ---------------------------------------------------------------------------

def test_arxiv_filter_restricts_sparse_and_passes_dense_filter(
    patch_deps: None, mock_client: MagicMock
) -> None:
    # The mock's dense hits ignore the filter, so drop them to isolate the sparse side.
    mock_client.query_points.return_value = _query_response([], DENSE_SCORES)
    results = search("attention convolution", k=6, alpha=0.0, arxiv_ids=["1002.0002"])

    assert results and {r.arxiv_id for r in results} == {"1002.0002"}
    query_filter = mock_client.query_points.call_args.kwargs["query_filter"]
    assert query_filter.must[0].key == "arxiv_id"
    assert list(query_filter.must[0].match.any) == ["1002.0002"]


def test_no_filter_by_default(patch_deps: None, mock_client: MagicMock) -> None:
    search("attention", k=3)
    assert mock_client.query_points.call_args.kwargs["query_filter"] is None
