"""Draft a topical gold set: realistic questions + which papers are relevant to each.

    uv run python -m src.evals.build_gold --n-topical 30 --n-unanswerable 6

Two LLM steps over the paper catalog (titles + abstracts):
1. write researcher-style questions that span several papers, plus questions on ML topics
   the corpus does NOT cover (to test whether the agent admits it cannot answer);
2. label, for each question, every paper whose abstract shows it addresses the question.

Labels come from abstracts only and are machine-made: spot-check them and set
``labelled_by`` to "human" for the items you have verified.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.agents.tools import PaperStore
from src.evals.datasets import GoldItem
from src.llm.client import LLMClient


class DraftQuestion(BaseModel):
    question: str
    kind: Literal["topical", "unanswerable"]
    intended_ids: list[str] = Field(
        default_factory=list, description="For topical questions, the 2+ papers the question is built around."
    )


class DraftQuestions(BaseModel):
    questions: list[DraftQuestion]


class Label(BaseModel):
    question_index: int
    relevant_ids: list[str] = Field(default_factory=list)


class Labels(BaseModel):
    labels: list[Label]


QUESTIONS_PROMPT = """\
You are building an evaluation set for a research assistant that answers questions over the \
catalog of papers below. Write:

- {n_topical} "topical" questions a machine-learning researcher would actually ask about a \
problem or idea. Where two to five papers share a theme (e.g. "attacks that survive model \
compression", "generative models for materials"), ask about the theme; otherwise ask about the \
problem one paper tackles. Put the papers you built the question around in intended_ids.
  Rules: never use a method, model, benchmark or dataset name, acronym, or a distinctive title \
phrase; describe the idea in plain words instead, so retrieval must match meaning, not strings. \
Good: "What are the failure modes of current defenses that try to stop safety alignment from being \
fine-tuned away?" Bad: "How does SIDESTEPPER break Vaccine and RepNoise?" Cover the breadth of \
the catalog, one question per theme.
- {n_unanswerable} "unanswerable" questions on machine-learning topics a reader might expect, \
which NO paper in the catalog addresses.

Make every question specific enough to grade."""

LABEL_PROMPT = """\
For each numbered question, list the arXiv ids of every paper in the catalog whose title or \
abstract shows that it directly addresses the question. Be strict: a paper that only shares \
keywords or a broad area is not relevant. Use an empty list when no paper is relevant."""


def catalog_text(store: PaperStore) -> str:
    papers = sorted(store.all_metadata(), key=lambda p: p.arxiv_id)
    return "\n\n".join(f"[{p.arxiv_id}] {p.title}\n{' '.join(p.abstract.split())}" for p in papers)


def draft_questions(llm: LLMClient, catalog: str, n_topical: int, n_unanswerable: int) -> list[DraftQuestion]:
    result = cast(
        DraftQuestions,
        llm.complete(
            [{"role": "user", "content": f"CATALOG\n\n{catalog}"}],
            system=QUESTIONS_PROMPT.format(n_topical=n_topical, n_unanswerable=n_unanswerable),
            response_model=DraftQuestions,
        ),
    )
    return result.questions


def label(llm: LLMClient, catalog: str, questions: list[str], valid_ids: set[str]) -> list[list[str]]:
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions))
    result = cast(
        Labels,
        llm.complete(
            [{"role": "user", "content": f"CATALOG\n\n{catalog}\n\nQUESTIONS\n\n{numbered}"}],
            system=LABEL_PROMPT,
            response_model=Labels,
        ),
    )
    by_index = {lab.question_index: lab.relevant_ids for lab in result.labels}
    # Keep only ids that exist in the corpus, de-duplicated in order.
    return [list(dict.fromkeys(a for a in by_index.get(i, []) if a in valid_ids)) for i in range(len(questions))]


def build(
    llm: LLMClient, store: PaperStore, n_topical: int, n_unanswerable: int, batch_size: int = 10
) -> list[GoldItem]:
    catalog = catalog_text(store)
    valid = {p.arxiv_id for p in store.all_metadata()}
    drafts = draft_questions(llm, catalog, n_topical, n_unanswerable)

    items: list[GoldItem] = []
    for start in range(0, len(drafts), batch_size):
        batch = drafts[start : start + batch_size]
        labels = label(llm, catalog, [d.question for d in batch], valid)
        for d, ids in zip(batch, labels):
            # An "unanswerable" draft that turns out to have relevant papers is kept as answerable.
            if d.kind == "topical" and not ids:
                # The independent labeller found no relevant paper: drop the ungradeable question.
                continue
            items.append(GoldItem(question=d.question, relevant_ids=ids, answerable=bool(ids)))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft a topical gold set with an LLM.")
    parser.add_argument("--n-topical", type=int, default=30)
    parser.add_argument("--n-unanswerable", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("evals/datasets/topical_gold.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.jsonl"))
    parser.add_argument("--model", default="claude-sonnet-4-6")
    args = parser.parse_args()

    load_dotenv()
    llm = LLMClient(model=args.model, max_tokens=8192, temperature=0.0)
    items = build(llm, PaperStore(metadata_path=args.metadata), args.n_topical, args.n_unanswerable)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(item.model_dump_json() + "\n" for item in items))
    answerable = [i for i in items if i.answerable]
    print(f"Wrote {len(items)} questions to {args.out}: {len(answerable)} answerable "
          f"(avg {sum(len(i.relevant_ids) for i in answerable) / max(1, len(answerable)):.1f} relevant papers), "
          f"{len(items) - len(answerable)} unanswerable")


if __name__ == "__main__":
    main()
