from __future__ import annotations

import json
from pathlib import Path

from src.agents.verifier import ClaimVerdict, VerificationResult
from src.evals.storage import ResultsStore
from src.evals.verifier_ablation import drafts_from_agent_run, run_verifier_ablation


def _verdict(v: str) -> ClaimVerdict:
    return ClaimVerdict(claim="c", arxiv_ids=["p1"], verdict=v, evidence_quote="", quote_found=True, reason="")


def _fix(question: str, answer: str) -> VerificationResult:
    revised = answer.replace("overreach", "narrowed")
    return VerificationResult(question, answer, revised, revised=revised != answer)


def _judge(question: str, answer: str) -> VerificationResult:
    # The draft has one unsupported claim; the rewrite has none.
    second = "unsupported" if "overreach" in answer else "supported"
    return VerificationResult(question, answer, answer, verdicts=[_verdict("supported"), _verdict(second)])


def test_ablation_scores_draft_and_rewrite_with_the_judge() -> None:
    report = run_verifier_ablation(
        [("q1", "fine answer with overreach"), ("q2", "already fine")], _fix, _judge, workers=2
    )
    assert report.n_answers == 2 and report.n_improved == 1
    rewritten, untouched = report.rows
    assert rewritten.was_revised and rewritten.revised == "fine answer with narrowed"
    assert (rewritten.off.faithfulness, rewritten.on.faithfulness) == (0.5, 1.0)
    # An answer the fixer leaves alone is scored as-is in both arms.
    assert not untouched.was_revised and untouched.revised == untouched.draft
    assert report.off.mean_faithfulness == 0.75 and report.on.mean_faithfulness == 1.0
    assert report.off.verdicts == {"supported": 3, "unsupported": 1}
    assert report.off.n_claims == report.on.n_claims == 4


def test_drafts_and_roundtrip(tmp_path: Path) -> None:
    run = tmp_path / "agent.json"
    run.write_text(json.dumps({"report": {"questions": [
        {"question": "a", "answerable": True, "runs": [{"answer": "x", "verification": {"n_claims": 1}}]},
        {"question": "b", "answerable": True, "runs": [{"answer": "y", "verification": None}]},
        {"question": "c", "answerable": False, "runs": [{"answer": "z", "verification": {"n_claims": 1}}]},
    ]}}))
    assert drafts_from_agent_run(run) == [("a", "x")]

    report = run_verifier_ablation([("a", "x overreach")], _fix, _judge, workers=1)
    store = ResultsStore(tmp_path / "results")
    store.save("verifier_ablation", report, {"judge_model": "j"})
    saved = store.list_runs("verifier_ablation")[0]
    assert saved.report["on"]["mean_faithfulness"] == 1.0 and saved.meta["judge_model"] == "j"
