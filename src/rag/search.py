"""Hybrid dense + sparse search over the Qdrant paper index."""

from __future__ import annotations

import atexit
import warnings
from dataclasses import dataclass, field
from typing import Any

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from src.rag.index import COLLECTION, EMBEDDING_MODEL, QDRANT_PATH

# ---------------------------------------------------------------------------
# Module-level caches
# ---------------------------------------------------------------------------
_embedding_model: TextEmbedding | None = None
_bm25_index: BM25Okapi | None = None
_bm25_chunks: list[dict[str, Any]] | None = None
_qdrant_client: Any = None


@dataclass
class SearchResult:
    chunk_id: str
    arxiv_id: str
    text: str
    section: str | None
    score: float          # final combined score
    dense_score: float    # raw cosine similarity before normalization
    sparse_score: float   # raw BM25 score before normalization
    metadata: dict[str, Any] = field(default_factory=dict)


def _get_client():
    # Opening a local Qdrant store loads the whole collection and takes a file lock,
    # so reuse one client per process instead of reopening it on every search.
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient
        _qdrant_client = QdrantClient(path=QDRANT_PATH)
        # Close before interpreter teardown, or its __del__ fails noisily at exit.
        atexit.register(_qdrant_client.close)
    return _qdrant_client


def _get_embedding_model() -> TextEmbedding:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = TextEmbedding(EMBEDDING_MODEL)
    return _embedding_model


def _build_bm25(client: Any) -> None:
    """Scroll all chunks from Qdrant and build a BM25 index. Cached in module globals."""
    global _bm25_index, _bm25_chunks
    payloads: list[dict[str, Any]] = []
    offset = None
    while True:
        batch, next_offset = client.scroll(
            collection_name=COLLECTION,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        payloads.extend(r.payload for r in batch)
        if next_offset is None:
            break
        offset = next_offset
    _bm25_chunks = payloads
    tokenized = [p.get("text", "").lower().split() for p in payloads]
    _bm25_index = BM25Okapi(tokenized)


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    span = hi - lo
    return [(v - lo) / span for v in values]


def search(
    query: str,
    k: int = 10,
    alpha: float = 0.5,
    rerank: bool = False,
    arxiv_ids: list[str] | None = None,
) -> list[SearchResult]:
    """Hybrid dense + sparse search over indexed paper chunks.

    Args:
        query: Natural-language query string.
        k: Maximum number of results to return.
        alpha: Dense weight in [0, 1]. alpha=1 → dense only; alpha=0 → sparse only.
        rerank: Intended to trigger cross-encoder reranking. Currently a no-op:
            fastembed does not expose a TextCrossEncoder and torch is excluded from
            this project. A UserWarning is emitted and hybrid results are returned.
        arxiv_ids: If given, only chunks from these papers are considered (used by the
            verifier to fetch evidence from the papers an answer cites).

    Returns:
        Up to *k* SearchResult objects sorted by descending combined score.
    """
    if rerank:
        warnings.warn(
            "rerank=True has no effect: fastembed does not support TextCrossEncoder "
            "and torch is excluded from this project. Returning hybrid results.",
            UserWarning,
            stacklevel=2,
        )

    client = _get_client()

    # --- Dense retrieval -------------------------------------------------- #
    model = _get_embedding_model()
    query_vector: list[float] = list(model.embed([query]))[0].tolist()
    query_filter = None
    if arxiv_ids:
        from qdrant_client.models import FieldCondition, Filter, MatchAny
        query_filter = Filter(must=[FieldCondition(key="arxiv_id", match=MatchAny(any=list(arxiv_ids)))])
    dense_hits = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=50,
        with_payload=True,
    ).points  # list[ScoredPoint]

    # --- Sparse retrieval (BM25) ------------------------------------------ #
    if _bm25_index is None:
        _build_bm25(client)

    assert _bm25_chunks is not None  # set by _build_bm25
    bm25_scores: list[float] = list(_bm25_index.get_scores(query.lower().split()))
    allowed = set(arxiv_ids) if arxiv_ids else None
    pool = [
        i for i in range(len(bm25_scores))
        if allowed is None or _bm25_chunks[i].get("arxiv_id") in allowed
    ]
    top_sparse_idx = sorted(pool, key=lambda i: bm25_scores[i], reverse=True)[:50]

    # --- Build candidate pool --------------------------------------------- #
    candidates: dict[str, dict[str, Any]] = {}

    for hit in dense_hits:
        cid: str = hit.payload["chunk_id"]
        candidates[cid] = {
            "dense_score": float(hit.score),
            "sparse_score": 0.0,
            "payload": hit.payload,
        }

    for idx in top_sparse_idx:
        payload = _bm25_chunks[idx]
        cid = payload["chunk_id"]
        score = float(bm25_scores[idx])
        if cid in candidates:
            candidates[cid]["sparse_score"] = score
        else:
            candidates[cid] = {
                "dense_score": 0.0,
                "sparse_score": score,
                "payload": payload,
            }

    if not candidates:
        return []

    # --- Min-max normalize independently, then combine -------------------- #
    cids = list(candidates)
    dense_raw = [candidates[c]["dense_score"] for c in cids]
    sparse_raw = [candidates[c]["sparse_score"] for c in cids]
    dense_norm = _minmax(dense_raw)
    sparse_norm = _minmax(sparse_raw)

    results: list[SearchResult] = []
    _payload_extra_keys = {"chunk_id", "arxiv_id", "text", "section", "position"}
    for i, cid in enumerate(cids):
        c = candidates[cid]
        p = c["payload"]
        combined = alpha * dense_norm[i] + (1.0 - alpha) * sparse_norm[i]
        results.append(
            SearchResult(
                chunk_id=cid,
                arxiv_id=p.get("arxiv_id", ""),
                text=p.get("text", ""),
                section=p.get("section"),
                score=combined,
                dense_score=c["dense_score"],
                sparse_score=c["sparse_score"],
                metadata={key: val for key, val in p.items() if key not in _payload_extra_keys},
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    return results[:k]
