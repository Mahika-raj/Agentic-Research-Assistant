from __future__ import annotations

import itertools

import pytest

from src.agents.agent import AgentResult, AgentStep, ToolCall
from src.evals.agent_eval import AgentRun, from_single, run_agent_eval
from src.evals.datasets import AgentExample

EXAMPLES = [
    AgentExample(question="q1", expected_ids=["p1"]),
    AgentExample(question="q2", expected_ids=["p2"]),
]


def test_scores_recall_citation_and_consistency() -> None:
    outputs = {
        "q1": itertools.cycle(
            [
                AgentRun(answer="yes [p1]", sources=["p1", "p9"], latency_s=1.0, tool_calls=2),
                AgentRun(answer="yes [p1]", sources=["p1"], latency_s=3.0, tool_calls=2),
            ]
        ),
        "q2": itertools.cycle([AgentRun(answer="no idea", sources=["p9"], latency_s=2.0)]),
    }
    # Identical answers embed identically; different answers are orthogonal.
    embed = lambda texts: [[1.0, 0.0] if "yes" in t else [0.0, 1.0] for t in texts]  # noqa: E731

    report = run_agent_eval(EXAMPLES, lambda q: next(outputs[q]), runs_per_question=2, embed_fn=embed)

    q1, q2 = report.questions
    assert q1.source_recall == 1.0 and q1.citation_rate == 1.0
    assert q1.answer_consistency == pytest.approx(1.0)
    assert q1.source_consistency == pytest.approx(0.5)  # {p1,p9} vs {p1}
    assert q2.source_recall == 0.0 and q2.citation_rate == 0.0
    assert report.overall.source_recall == 0.5
    assert report.overall.n_runs == 4 and report.overall.n_errors == 0
    assert report.overall.latency_p50_s == pytest.approx(2.0)


def test_runner_errors_are_recorded_not_raised() -> None:
    def flaky(question: str) -> AgentRun:
        raise RuntimeError("boom")

    report = run_agent_eval(EXAMPLES[:1], flaky, runs_per_question=2)
    assert report.overall.n_errors == 2
    assert report.questions[0].runs[0].error == "RuntimeError: boom"
    assert report.questions[0].source_recall == 0.0


def test_from_single_maps_fields() -> None:
    result = AgentResult(
        run_id="r", question="q", answer="a", sources=["p1"], stop_reason="end_turn",
        input_tokens=5, output_tokens=6, latency_s=1.5,
        steps=[AgentStep(iteration=1, text="", tool_calls=[ToolCall("search_papers", {}, "", False, 0.1)])],
    )
    run = from_single(result)
    assert run.tool_calls == 1 and run.input_tokens == 5 and run.sources == ["p1"]
