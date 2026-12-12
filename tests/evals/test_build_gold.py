from __future__ import annotations

from typing import Any

from src.agents.tools import PaperStore
from src.evals.build_gold import DraftQuestion, DraftQuestions, Label, Labels, build
from src.evals.datasets import load_gold
from tests.agents.conftest import paper_store  # noqa: F401 — fixture


class GoldLLM:
    def complete(self, messages, system=None, tools=None, response_model=None) -> Any:  # noqa: ANN001
        if response_model is DraftQuestions:
            return DraftQuestions(questions=[
                DraftQuestion(question="How do attacks defeat safety fine-tuning defenses?", kind="topical"),
                DraftQuestion(question="A question nobody can label", kind="topical"),
                DraftQuestion(question="What do papers say about federated learning?", kind="unanswerable"),
            ])
        return Labels(labels=[
            Label(question_index=0, relevant_ids=["2605.00001", "9999.99999", "2605.00001"]),
            Label(question_index=1, relevant_ids=[]),
            Label(question_index=2, relevant_ids=[]),
        ])


def test_build_filters_and_validates(paper_store: PaperStore, tmp_path) -> None:  # noqa: F811
    items = build(GoldLLM(), paper_store, n_topical=2, n_unanswerable=1)  # type: ignore[arg-type]

    # Unknown and duplicate ids dropped; unlabelled topical question dropped.
    assert [i.question for i in items] == [
        "How do attacks defeat safety fine-tuning defenses?",
        "What do papers say about federated learning?",
    ]
    assert items[0].relevant_ids == ["2605.00001"] and items[0].answerable
    assert items[1].relevant_ids == [] and not items[1].answerable
    assert all(i.labelled_by == "llm" for i in items)

    path = tmp_path / "gold.jsonl"
    path.write_text("".join(i.model_dump_json() + "\n" for i in items))
    loaded = load_gold(path)
    assert loaded[0].as_retrieval().kind == "topical"
    assert loaded[1].as_agent().answerable is False
