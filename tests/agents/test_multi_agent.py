from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from src.agents.agent import AgentResult, AgentStep
from src.agents.multi_agent import (
    AnalystReport,
    Finding,
    MultiAgentOrchestrator,
    ResearchPlan,
    SubQuestion,
)
from src.agents.tracing import TraceWriter, read_jsonl


class PipelineLLM:
    """Fake LLMClient.complete: answers each stage by its response_model."""

    def __init__(self, plan: ResearchPlan) -> None:
        self.plan = plan
        self.prompts: dict[str, str] = {}

    def complete(self, messages, system=None, tools=None, response_model=None) -> Any:  # noqa: ANN001
        content = messages[-1]["content"]
        if response_model is ResearchPlan:
            self.prompts["plan"] = content
            return self.plan
        if response_model is AnalystReport:
            self.prompts["analysis"] = content
            return AnalystReport(
                key_findings=[Finding(claim="Defenses fail.", arxiv_ids=["2605.00001"])],
                gaps=["No data on video."],
            )
        self.prompts["write"] = content
        return "Final answer [2605.00001]."


class FakeResearcher:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.trace_flags: list[bool] = []
        self._lock = threading.Lock()

    def run(self, question: str, trace: bool = True) -> AgentResult:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.trace_flags.append(trace)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        source = "2605.00001" if "defense" in question else "2605.00002"
        return AgentResult(
            run_id="r",
            question=question,
            answer=f"Report on {question} [{source}]",
            steps=[AgentStep(iteration=1, text="done")],
            sources=[source, "2605.00001"],
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
            latency_s=self.delay,
        )


def _plan(*questions: str) -> ResearchPlan:
    return ResearchPlan(sub_questions=[SubQuestion(question=q, rationale="r") for q in questions])


def test_pipeline_runs_all_stages() -> None:
    llm = PipelineLLM(_plan("defense methods?", "video decoders?"))
    researcher = FakeResearcher()
    orch = MultiAgentOrchestrator(llm, researcher)  # type: ignore[arg-type]

    result = orch.run("Main question")

    assert [r.question for r in result.research] == ["defense methods?", "video decoders?"]
    assert result.answer == "Final answer [2605.00001]."
    assert result.analysis.key_findings[0].arxiv_ids == ["2605.00001"]
    # Sources are de-duplicated across researchers, first-seen order.
    assert result.sources == ["2605.00001", "2605.00002"]
    # Analyst sees every researcher report; writer sees the analyst JSON.
    assert "Report on defense methods?" in llm.prompts["analysis"]
    assert "Report on video decoders?" in llm.prompts["analysis"]
    assert "Defenses fail." in llm.prompts["write"]
    # Researcher runs are not traced individually.
    assert researcher.trace_flags == [False, False]


def test_researchers_run_concurrently_with_limit() -> None:
    llm = PipelineLLM(_plan("a", "b", "c", "d"))
    researcher = FakeResearcher(delay=0.05)
    orch = MultiAgentOrchestrator(llm, researcher, max_sub_questions=4, max_concurrency=2)  # type: ignore[arg-type]

    result = orch.run("q")

    assert len(result.research) == 4
    assert researcher.max_active == 2


def test_plan_is_capped_and_never_empty() -> None:
    llm = PipelineLLM(_plan("a", "b", "c", "d", "e"))
    orch = MultiAgentOrchestrator(llm, FakeResearcher(), max_sub_questions=2)  # type: ignore[arg-type]
    assert [s.question for s in orch.plan("q").sub_questions] == ["a", "b"]

    empty = MultiAgentOrchestrator(PipelineLLM(_plan()), FakeResearcher())  # type: ignore[arg-type]
    assert [s.question for s in empty.plan("original question").sub_questions] == ["original question"]


def test_multi_run_is_traced(tmp_path: Path) -> None:
    llm = PipelineLLM(_plan("defense?"))
    orch = MultiAgentOrchestrator(llm, FakeResearcher(), tracer=TraceWriter(tmp_path))  # type: ignore[arg-type]
    result = orch.run("q")

    rows = read_jsonl(tmp_path / "agent_runs.jsonl")
    assert len(rows) == 1
    assert rows[0]["kind"] == "multi"
    assert rows[0]["run_id"] == result.run_id
    assert rows[0]["result"]["plan"]["sub_questions"][0]["question"] == "defense?"
    assert rows[0]["result"]["analysis"]["gaps"] == ["No data on video."]
    assert rows[0]["result"]["research"][0]["answer"].startswith("Report on")


def test_verifier_stage_replaces_answer() -> None:
    from src.agents.verifier import VerificationResult

    class FakeVerifier:
        def verify(self, question: str, answer: str, revise: bool = True) -> VerificationResult:
            return VerificationResult(question=question, original_answer=answer,
                                      revised_answer="Checked answer.", revised=True)

    orch = MultiAgentOrchestrator(PipelineLLM(_plan("defense?")), FakeResearcher(), verifier=FakeVerifier())  # type: ignore[arg-type]
    result = orch.run("q")
    assert result.draft_answer == "Final answer [2605.00001]."
    assert result.answer == "Checked answer."
    assert result.verification is not None and result.verification.revised
