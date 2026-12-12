from __future__ import annotations

from typing import Any

from src.evals.judges import AbstentionJudge, AbstentionJudgment


class JudgeLLM:
    def __init__(self, abstained: bool) -> None:
        self.abstained = abstained
        self.seen: str = ""

    def complete(self, messages, system=None, tools=None, response_model=None) -> Any:  # noqa: ANN001
        self.seen = messages[-1]["content"]
        assert response_model is AbstentionJudgment
        return AbstentionJudgment(abstained=self.abstained)


def test_abstention_judge_passes_question_and_answer() -> None:
    llm = JudgeLLM(abstained=True)
    assert AbstentionJudge(llm)("Q?", "The corpus does not cover this.") is True  # type: ignore[arg-type]
    assert "Question: Q?" in llm.seen and "The corpus does not cover this." in llm.seen
    assert AbstentionJudge(JudgeLLM(abstained=False))("Q?", "A.") is False  # type: ignore[arg-type]
