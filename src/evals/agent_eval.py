"""Agent evaluation: retrieval of the right papers, citations, faithfulness, abstention,
latency, cost and run-to-run consistency."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations

from pydantic import BaseModel, Field

from src.agents.agent import AgentResult
from src.agents.multi_agent import MultiAgentResult
from src.agents.verifier import VerificationResult, cited_ids
from src.evals.datasets import AgentExample
from src.evals.metrics import jaccard, mean, mean_pairwise_cosine, percentile

EmbedFn = Callable[[list[str]], list[list[float]]]
VerifyFn = Callable[[str, str], VerificationResult]
AbstainFn = Callable[[str, str], bool]


class VerificationSummary(BaseModel):
    n_claims: int
    supported: int
    partially_supported: int
    unsupported: int
    no_citation: int
    faithfulness: float
    revised: bool


def summarize_verification(v: VerificationResult) -> VerificationSummary:
    return VerificationSummary(
        n_claims=v.n_claims,
        supported=v.count("supported"),
        partially_supported=v.count("partially_supported"),
        unsupported=v.count("unsupported"),
        no_citation=v.count("no_citation"),
        faithfulness=v.faithfulness,
        revised=v.revised,
    )


class AgentRun(BaseModel):
    """Mode-agnostic view of one agent run."""

    answer: str = ""
    sources: list[str] = Field(default_factory=list)  # papers the tools surfaced
    cited: list[str] = Field(default_factory=list)  # papers the answer cites
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    error: str | None = None
    verification: VerificationSummary | None = None
    abstained: bool | None = None


def from_single(result: AgentResult) -> AgentRun:
    return AgentRun(
        answer=result.answer,
        sources=result.sources,
        cited=cited_ids(result.answer),
        latency_s=result.latency_s,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        tool_calls=result.tool_call_count,
    )


def from_multi(result: MultiAgentResult) -> AgentRun:
    # Token counts cover the researchers; planner/analyst/writer calls are in llm_calls.jsonl.
    # The answer is the draft: verification (if any) is applied by the eval, like single mode.
    answer = result.draft_answer or result.answer
    return AgentRun(
        answer=answer,
        sources=result.sources,
        cited=cited_ids(answer),
        latency_s=result.latency_s,
        input_tokens=sum(r.input_tokens for r in result.research),
        output_tokens=sum(r.output_tokens for r in result.research),
        tool_calls=sum(r.tool_call_count for r in result.research),
    )


class AgentQuestionResult(BaseModel):
    question: str
    expected_ids: list[str]
    answerable: bool = True
    runs: list[AgentRun]
    source_recall: float     # share of runs whose tools surfaced an expected paper
    citation_rate: float     # share of runs whose answer cites an expected paper
    abstention_rate: float | None = None  # share of judged runs that abstained
    faithfulness: float | None = None  # mean over verified runs
    answer_consistency: float  # mean pairwise cosine similarity of answer embeddings
    source_consistency: float  # mean pairwise Jaccard similarity of source sets
    latency_mean_s: float


class AgentEvalSummary(BaseModel):
    n_questions: int
    n_runs: int
    n_errors: int
    source_recall: float          # answerable questions only
    citation_rate: float          # answerable questions only
    answer_consistency: float
    source_consistency: float
    latency_p50_s: float
    latency_p95_s: float
    mean_input_tokens: float
    mean_output_tokens: float
    mean_tool_calls: float
    # Hallucination / grounding (None when not measured)
    faithfulness: float | None = None            # share of claims fully supported, mean over verified runs
    unsupported_claim_rate: float | None = None  # unsupported + uncited claims / all claims
    revised_rate: float | None = None            # share of verified answers the verifier had to revise
    n_verified: int = 0
    # Abstention (None when not measured)
    correct_abstention_rate: float | None = None  # unanswerable questions where the agent said so
    false_abstention_rate: float | None = None    # answerable questions where it wrongly gave up


class AgentEvalReport(BaseModel):
    mode: str
    runs_per_question: int
    overall: AgentEvalSummary
    questions: list[AgentQuestionResult]


def _score_question(ex: AgentExample, runs: list[AgentRun], embed_fn: EmbedFn | None) -> AgentQuestionResult:
    ok = [r for r in runs if r.error is None]
    expected = set(ex.expected_ids)

    if expected and ok:
        source_recall = mean([1.0 if expected & set(r.sources) else 0.0 for r in ok])
        citation_rate = mean([1.0 if expected & set(r.cited or cited_ids(r.answer)) else 0.0 for r in ok])
    else:
        source_recall = citation_rate = 0.0

    answers = [r.answer for r in ok if r.answer]
    if embed_fn is not None and len(answers) >= 2:
        answer_consistency = mean_pairwise_cosine(embed_fn(answers))
    else:
        answer_consistency = 1.0 if len(answers) < 2 else 0.0

    source_sets = [set(r.sources) for r in ok]
    source_consistency = (
        mean([jaccard(a, b) for a, b in combinations(source_sets, 2)]) if len(source_sets) >= 2 else 1.0
    )

    judged = [r.abstained for r in ok if r.abstained is not None]
    verified = [r.verification.faithfulness for r in ok if r.verification is not None]

    return AgentQuestionResult(
        question=ex.question,
        expected_ids=ex.expected_ids,
        answerable=ex.answerable,
        runs=runs,
        source_recall=source_recall,
        citation_rate=citation_rate,
        abstention_rate=mean([1.0 if a else 0.0 for a in judged]) if judged else None,
        faithfulness=mean(verified) if verified else None,
        answer_consistency=answer_consistency,
        source_consistency=source_consistency,
        latency_mean_s=mean([r.latency_s for r in ok]),
    )


def run_agent_eval(
    examples: Sequence[AgentExample],
    runner: Callable[[str], AgentRun],
    runs_per_question: int = 3,
    embed_fn: EmbedFn | None = None,
    mode: str = "single",
    verify_fn: VerifyFn | None = None,
    verify_runs: int = 1,
    abstain_fn: AbstainFn | None = None,
) -> AgentEvalReport:
    """Run each question ``runs_per_question`` times and score the outcomes.

    ``verify_fn`` fact-checks the first ``verify_runs`` runs of each answerable question;
    ``abstain_fn`` judges every successful run for abstention. A run that raises is
    recorded with its error and excluded from quality metrics.
    """
    questions: list[AgentQuestionResult] = []
    for ex in examples:
        runs: list[AgentRun] = []
        for i in range(runs_per_question):
            try:
                run = runner(ex.question)
                if abstain_fn is not None:
                    run.abstained = abstain_fn(ex.question, run.answer)
                if verify_fn is not None and ex.answerable and i < verify_runs:
                    run.verification = summarize_verification(verify_fn(ex.question, run.answer))
                runs.append(run)
            except Exception as exc:  # noqa: BLE001 — record and continue the eval
                runs.append(AgentRun(error=f"{type(exc).__name__}: {exc}"))
        questions.append(_score_question(ex, runs, embed_fn))

    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    all_runs = [r for q in questions for r in q.runs]
    ok_runs = [r for r in all_runs if r.error is None]
    latencies = [r.latency_s for r in ok_runs]
    verifications = [r.verification for r in ok_runs if r.verification is not None]
    total_claims = sum(v.n_claims for v in verifications)

    def _abstain_rate(qs: list[AgentQuestionResult]) -> float | None:
        rates = [q.abstention_rate for q in qs if q.abstention_rate is not None]
        return mean(rates) if rates else None

    overall = AgentEvalSummary(
        n_questions=len(questions),
        n_runs=len(all_runs),
        n_errors=len(all_runs) - len(ok_runs),
        source_recall=mean([q.source_recall for q in answerable]),
        citation_rate=mean([q.citation_rate for q in answerable]),
        answer_consistency=mean([q.answer_consistency for q in questions]),
        source_consistency=mean([q.source_consistency for q in questions]),
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
        mean_input_tokens=mean([float(r.input_tokens) for r in ok_runs]),
        mean_output_tokens=mean([float(r.output_tokens) for r in ok_runs]),
        mean_tool_calls=mean([float(r.tool_calls) for r in ok_runs]),
        faithfulness=mean([v.faithfulness for v in verifications]) if verifications else None,
        unsupported_claim_rate=(
            sum(v.unsupported + v.no_citation for v in verifications) / total_claims if total_claims else None
        ),
        revised_rate=mean([1.0 if v.revised else 0.0 for v in verifications]) if verifications else None,
        n_verified=len(verifications),
        correct_abstention_rate=_abstain_rate(unanswerable),
        false_abstention_rate=_abstain_rate(answerable),
    )
    return AgentEvalReport(mode=mode, runs_per_question=runs_per_question, overall=overall, questions=questions)
