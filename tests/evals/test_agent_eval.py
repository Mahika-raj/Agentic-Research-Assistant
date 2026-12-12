from __future__ import annotations

import itertools

import pytest

from src.agents.agent import AgentResult, AgentStep, ToolCall
from src.evals.agent_eval import AgentRun, from_single, run_agent_eval
from src.evals.datasets import AgentExample

EXAMPLES = [
    AgentExample(question="q1", expected_ids=["2605.00001"]),
    AgentExample(question="q2", expected_ids=["2605.00002"]),
]


def test_scores_recall_citation_and_consistency() -> None:
    outputs = {
        "q1": itertools.cycle(
            [
                AgentRun(answer="yes [2605.00001]", sources=["2605.00001", "2605.00009"], latency_s=1.0, tool_calls=2),
                AgentRun(answer="yes [2605.00001]", sources=["2605.00001"], latency_s=3.0, tool_calls=2),
            ]
        ),
        "q2": itertools.cycle([AgentRun(answer="no idea", sources=["2605.00009"], latency_s=2.0)]),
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
        run_id="r", question="q", answer="a", sources=["2605.00001"], stop_reason="end_turn",
        input_tokens=5, output_tokens=6, latency_s=1.5,
        steps=[AgentStep(iteration=1, text="", tool_calls=[ToolCall("search_papers", {}, "", False, 0.1)])],
    )
    run = from_single(result)
    assert run.tool_calls == 1 and run.input_tokens == 5 and run.sources == ["2605.00001"]


def test_verification_and_abstention_metrics() -> None:
    from src.agents.verifier import ClaimVerdict, VerificationResult

    examples = [
        AgentExample(question="answerable", expected_ids=["2605.00001"]),
        AgentExample(question="unanswerable", expected_ids=[], answerable=False),
    ]

    def runner(q: str) -> AgentRun:
        return AgentRun(answer="Not covered by the corpus." if q == "unanswerable" else "Yes [2605.00001].")

    def verify(question: str, answer: str) -> VerificationResult:
        return VerificationResult(
            question=question, original_answer=answer, revised_answer=answer, revised=True,
            verdicts=[
                ClaimVerdict("a", ["2605.00001"], "supported", "q", True, ""),
                ClaimVerdict("b", ["2605.00001"], "unsupported", "", False, ""),
                ClaimVerdict("c", [], "no_citation", "", False, ""),
                ClaimVerdict("d", ["2605.00001"], "supported", "q", True, ""),
            ],
        )

    verified_questions: list[str] = []

    def counting_verify(question: str, answer: str) -> VerificationResult:
        verified_questions.append(question)
        return verify(question, answer)

    report = run_agent_eval(
        examples, runner, runs_per_question=2, verify_fn=counting_verify, verify_runs=1,
        abstain_fn=lambda q, a: "Not covered" in a,
    )
    s = report.overall
    # Only the first run of the answerable question is verified.
    assert verified_questions == ["answerable"]
    assert s.n_verified == 1
    assert s.faithfulness == 0.5
    assert s.unsupported_claim_rate == 0.5
    assert s.revised_rate == 1.0
    assert s.correct_abstention_rate == 1.0
    assert s.false_abstention_rate == 0.0
    # Source/citation metrics are computed on answerable questions only.
    assert s.citation_rate == 1.0
