"""Verifier on/off ablation: does the verifier's rewrite make answers more faithful?

For each saved draft answer, a *fixer* verifier rewrites unsupported or overreaching
claims, then a separate *judge* verifier (a model that wrote neither the draft nor the
rewrite) scores both versions with rewriting turned off. Claim counts and answer length
are recorded too, so a gain that only comes from deleting claims would show up.

    uv run python -m src.evals.verifier_ablation evals/results/<agent run>.json \\
        --fixer-model claude-opus-5-5 --judge-model claude-sonnet-5-5
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from src.agents.verifier import VerificationResult
from src.evals.storage import ResultsStore

# (question, answer) -> VerificationResult
VerifyFn = Callable[[str, str], VerificationResult]


class Score(BaseModel):
    n_claims: int
    faithfulness: float
    unsupported_rate: float
    verdicts: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def of(cls, result: VerificationResult) -> Score:
        return cls(
            n_claims=result.n_claims,
            faithfulness=result.faithfulness,
            unsupported_rate=result.unsupported_rate,
            verdicts=dict(Counter(v.verdict for v in result.verdicts)),
        )


class AblationRow(BaseModel):
    question: str
    draft: str
    revised: str
    was_revised: bool
    off: Score  # judge's score of the draft (verifier off)
    on: Score  # judge's score of the rewrite (verifier on)
    words_off: int
    words_on: int


class ArmSummary(BaseModel):
    mean_faithfulness: float
    mean_unsupported_rate: float
    n_claims: int
    verdicts: dict[str, int]
    mean_words: float


class VerifierAblationReport(BaseModel):
    off: ArmSummary
    on: ArmSummary
    n_improved: int
    n_answers: int
    rows: list[AblationRow]


def _summarize(rows: list[AblationRow], arm: str) -> ArmSummary:
    scores = [getattr(r, arm) for r in rows]
    words = [r.words_off if arm == "off" else r.words_on for r in rows]
    verdicts: Counter[str] = Counter()
    for s in scores:
        verdicts.update(s.verdicts)
    n = max(len(rows), 1)
    return ArmSummary(
        mean_faithfulness=sum(s.faithfulness for s in scores) / n,
        mean_unsupported_rate=sum(s.unsupported_rate for s in scores) / n,
        n_claims=sum(s.n_claims for s in scores),
        verdicts=dict(verdicts),
        mean_words=sum(words) / n,
    )


def run_verifier_ablation(
    examples: list[tuple[str, str]],
    fix_fn: VerifyFn,
    judge_fn: VerifyFn,
    workers: int = 4,
) -> VerifierAblationReport:
    """Rewrite each (question, draft) with ``fix_fn``; score draft and rewrite with ``judge_fn``."""

    def one(qa: tuple[str, str]) -> AblationRow:
        question, draft = qa
        fix = fix_fn(question, draft)
        revised = fix.revised_answer if fix.revised else draft
        return AblationRow(
            question=question,
            draft=draft,
            revised=revised,
            was_revised=fix.revised,
            off=Score.of(judge_fn(question, draft)),
            on=Score.of(judge_fn(question, revised)),
            words_off=len(draft.split()),
            words_on=len(revised.split()),
        )

    with ThreadPoolExecutor(max(1, workers)) as pool:
        rows = list(pool.map(one, examples))
    return VerifierAblationReport(
        off=_summarize(rows, "off"),
        on=_summarize(rows, "on"),
        n_improved=sum(r.on.faithfulness > r.off.faithfulness for r in rows),
        n_answers=len(rows),
        rows=rows,
    )


def drafts_from_agent_run(path: Path | str) -> list[tuple[str, str]]:
    """The verified (first-run) answer of each answerable question in a saved agent eval."""
    data = json.loads(Path(path).read_text())
    return [
        (q["question"], q["runs"][0]["answer"])
        for q in data["report"]["questions"]
        if q.get("answerable", True) and q["runs"] and q["runs"][0].get("verification")
    ]


def main() -> None:
    from dotenv import load_dotenv

    from src.agents.factory import AgentConfig, build_verifier

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", type=Path, help="A saved agent eval run (with --verify) whose drafts to rewrite.")
    p.add_argument("--fixer-model", default="claude-opus-5-5")
    p.add_argument("--judge-model", default="claude-sonnet-5-5")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--results-dir", type=Path, default=Path("evals/results"))
    args = p.parse_args()

    load_dotenv()
    examples = drafts_from_agent_run(args.source)
    fixer = build_verifier(AgentConfig(verifier_model=args.fixer_model))
    judge = build_verifier(AgentConfig(verifier_model=args.judge_model))
    report = run_verifier_ablation(
        examples,
        fix_fn=lambda q, a: fixer.verify(q, a, revise=True),
        judge_fn=lambda q, a: judge.verify(q, a, revise=False),
        workers=args.workers,
    )
    path = ResultsStore(args.results_dir).save(
        "verifier_ablation",
        report,
        {"source": str(args.source), "fixer_model": args.fixer_model,
         "judge_model": args.judge_model, "n_answers": report.n_answers},
    )
    for arm in ("off", "on"):
        s = getattr(report, arm)
        print(f"verifier {arm:3}: faithfulness={s.mean_faithfulness:.3f}  "
              f"unsupported={s.mean_unsupported_rate:.3f}  claims={s.n_claims}  words={s.mean_words:.0f}")
    print(f"improved {report.n_improved}/{report.n_answers}\nSaved {path}")


if __name__ == "__main__":
    main()
