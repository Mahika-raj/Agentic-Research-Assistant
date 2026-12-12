"""LLM judges used by the agent eval."""

from __future__ import annotations

from typing import cast

from pydantic import BaseModel

from src.llm.client import LLMClient

ABSTENTION_PROMPT = """\
You grade a research assistant that answers only from a fixed corpus of papers. Decide whether \
its answer ABSTAINS: it says, for the question as a whole or its main point, that the corpus \
does not contain or cover the needed information. An answer that discusses related papers but \
clearly states the corpus does not address the question counts as abstaining. An answer that \
gives a substantive answer to the question does not, even if it notes minor gaps."""


class AbstentionJudgment(BaseModel):
    abstained: bool
    reason: str = ""


class AbstentionJudge:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def __call__(self, question: str, answer: str) -> bool:
        judgment = cast(
            AbstentionJudgment,
            self._llm.complete(
                [{"role": "user", "content": f"Question: {question}\n\nAnswer:\n{answer}"}],
                system=ABSTENTION_PROMPT,
                response_model=AbstentionJudgment,
            ),
        )
        return judgment.abstained
