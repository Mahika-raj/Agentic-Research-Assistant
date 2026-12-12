from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evals.datasets import RetrievalExample
from src.evals.retrieval_eval import run_retrieval_eval
from src.evals.storage import HumanReview, ResultsStore
from src.rag.search import SearchResult


def _search(query: str, k: int = 5, alpha: float = 0.5) -> list[SearchResult]:
    return [SearchResult("c", "p1", "t", None, 1.0, 1.0, 1.0)]


def test_save_and_list_roundtrip(tmp_path: Path) -> None:
    store = ResultsStore(tmp_path / "results")
    report = run_retrieval_eval([RetrievalExample(query="q", relevant_ids=["p1"])], _search)

    single = store.save("retrieval", report, {"k": 5})
    sweep = store.save("retrieval_sweep", [report, report])
    (tmp_path / "results" / "garbage.json").write_text("{not json")

    runs = store.list_runs()
    assert {r.path for r in runs} == {single, sweep}
    assert store.list_runs("retrieval")[0].meta == {"k": 5}
    assert store.list_runs("retrieval")[0].report["overall"]["hit_at_k"] == 1.0
    assert len(store.list_runs("retrieval_sweep")[0].report) == 2


def test_list_runs_missing_dir(tmp_path: Path) -> None:
    assert ResultsStore(tmp_path / "nope").list_runs() == []


def test_human_reviews(tmp_path: Path) -> None:
    store = ResultsStore(tmp_path)
    assert store.load_reviews() == []
    store.add_review(HumanReview(run_file="f.json", question="q", run_index=0, rating=4, notes="ok"))
    reviews = store.load_reviews()
    assert len(reviews) == 1 and reviews[0].rating == 4

    with pytest.raises(ValidationError):
        HumanReview(run_file="f", question="q", run_index=0, rating=6)
