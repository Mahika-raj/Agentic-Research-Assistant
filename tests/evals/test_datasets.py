from __future__ import annotations

import json
from pathlib import Path

from src.agents.tools import PaperStore
from src.evals.datasets import (
    _middle_sentence,
    build_agent_question_set,
    build_known_item_set,
    load_agent_jsonl,
    load_retrieval_jsonl,
)
from tests.agents.conftest import paper_store  # noqa: F401 — fixture


def test_known_item_set_has_title_and_sentence_queries(paper_store: PaperStore) -> None:  # noqa: F811
    examples = build_known_item_set(paper_store, n=10, seed=0)
    kinds = sorted(e.kind for e in examples)
    assert kinds == ["abstract_sentence", "abstract_sentence", "title", "title"]
    for e in examples:
        assert len(e.relevant_ids) == 1
        meta = paper_store.get_metadata(e.relevant_ids[0])
        assert meta is not None
        if e.kind == "title":
            assert e.query == meta.title
        else:
            assert e.query in meta.abstract


def test_known_item_set_is_deterministic(paper_store: PaperStore) -> None:  # noqa: F811
    a = build_known_item_set(paper_store, n=1, seed=3)
    b = build_known_item_set(paper_store, n=1, seed=3)
    assert a == b


def test_middle_sentence_skips_first_and_short_sentences() -> None:
    abstract = "First sentence is the hook here. Short. The second long sentence has many words in it. Last one also has quite a few words."
    assert _middle_sentence(abstract) == "Last one also has quite a few words."
    assert _middle_sentence("Too short.") is None


def test_agent_question_set(paper_store: PaperStore) -> None:  # noqa: F811
    examples = build_agent_question_set(paper_store, n=2)
    assert len(examples) == 2
    for e in examples:
        meta = paper_store.get_metadata(e.expected_ids[0])
        assert meta is not None and meta.title in e.question


def test_load_custom_jsonl(tmp_path: Path) -> None:
    r = tmp_path / "r.jsonl"
    r.write_text(json.dumps({"query": "q", "relevant_ids": ["1", "2"]}) + "\n\n")
    loaded = load_retrieval_jsonl(r)
    assert loaded[0].relevant_ids == ["1", "2"] and loaded[0].kind == "custom"

    a = tmp_path / "a.jsonl"
    a.write_text(json.dumps({"question": "why?", "expected_ids": ["1"]}) + "\n")
    assert load_agent_jsonl(a)[0].question == "why?"
