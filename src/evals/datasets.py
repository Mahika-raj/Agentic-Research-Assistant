"""Eval datasets.

There is no hand-labelled relevance set for this corpus, so the default datasets are
*known-item* sets derived from paper metadata: each query is built from one paper
(its title, or one sentence from the middle of its abstract) and that paper is the
relevant item. A custom JSONL gold set can be loaded instead.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.agents.tools import PaperMetadata, PaperStore

QueryKind = Literal["title", "abstract_sentence", "topical", "custom"]


class RetrievalExample(BaseModel):
    query: str
    relevant_ids: list[str]
    kind: QueryKind = "custom"


class AgentExample(BaseModel):
    question: str
    expected_ids: list[str] = Field(default_factory=list)
    answerable: bool = True  # False = the corpus does not cover it; the agent should say so


class GoldItem(BaseModel):
    """One question of the topical gold set (see src/evals/build_gold.py)."""

    question: str
    relevant_ids: list[str] = Field(default_factory=list)
    answerable: bool = True
    labelled_by: str = "llm"  # "llm" until a person has checked the labels, then "human"

    def as_retrieval(self) -> RetrievalExample:
        return RetrievalExample(query=self.question, relevant_ids=self.relevant_ids, kind="topical")

    def as_agent(self) -> AgentExample:
        return AgentExample(question=self.question, expected_ids=self.relevant_ids, answerable=self.answerable)


def load_gold(path: Path | str) -> list[GoldItem]:
    with Path(path).open() as f:
        return [GoldItem.model_validate_json(line) for line in f if line.strip()]


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _middle_sentence(abstract: str, min_words: int = 8) -> str | None:
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(" ".join(abstract.split())) if s.strip()]
    candidates = [s for s in sentences[1:] if len(s.split()) >= min_words] or [
        s for s in sentences if len(s.split()) >= min_words
    ]
    if not candidates:
        return None
    return candidates[len(candidates) // 2]


def _sample_papers(store: PaperStore, n: int, seed: int) -> list[PaperMetadata]:
    papers = sorted(store.all_metadata(), key=lambda p: p.arxiv_id)
    rng = random.Random(seed)
    rng.shuffle(papers)
    return papers[:n]


def build_known_item_set(store: PaperStore, n: int = 50, seed: int = 0) -> list[RetrievalExample]:
    """Two queries per sampled paper: its title and a mid-abstract sentence."""
    examples: list[RetrievalExample] = []
    for paper in _sample_papers(store, n, seed):
        if paper.title:
            examples.append(
                RetrievalExample(query=paper.title, relevant_ids=[paper.arxiv_id], kind="title")
            )
        sentence = _middle_sentence(paper.abstract)
        if sentence:
            examples.append(
                RetrievalExample(
                    query=sentence, relevant_ids=[paper.arxiv_id], kind="abstract_sentence"
                )
            )
    return examples


def build_agent_question_set(store: PaperStore, n: int = 5, seed: int = 0) -> list[AgentExample]:
    """Questions that should lead the agent to one specific paper."""
    return [
        AgentExample(
            question=(
                f'What problem does the paper "{p.title}" address, what approach does it '
                "propose, and what are its main results?"
            ),
            expected_ids=[p.arxiv_id],
        )
        for p in _sample_papers(store, n, seed)
        if p.title
    ]


def load_retrieval_jsonl(path: Path | str) -> list[RetrievalExample]:
    """Load ``{"query": ..., "relevant_ids": [...]}`` lines."""
    rows: list[RetrievalExample] = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                rows.append(RetrievalExample.model_validate({"kind": "custom", **json.loads(line)}))
    return rows


def load_agent_jsonl(path: Path | str) -> list[AgentExample]:
    """Load ``{"question": ..., "expected_ids": [...]}`` lines."""
    with Path(path).open() as f:
        return [AgentExample.model_validate(json.loads(line)) for line in f if line.strip()]
