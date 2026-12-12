"""Agent evaluation: source recall, citation rate, latency and run-to-run consistency."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations

from pydantic import BaseModel, Field

from src.agents.agent import AgentResult
from src.agents.multi_agent import MultiAgentResult
from src.evals.datasets import AgentExample
from src.evals.metrics import jaccard, mean, mean_pairwise_cosine, percentile

EmbedFn = Callable[[list[str]], list[list[float]]]


class AgentRun(BaseModel):
    """Mode-agnostic view of one agent run."""

    answer: str = ""
    sources: list[str] = Field(default_factory=list)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    error: str | None = None


def from_single(result: AgentResult) -> AgentRun:
    return AgentRun(
        answer=result.answer,
        sources=result.sources,
        latency_s=result.latency_s,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        tool_calls=result.tool_call_count,
    )


def from_multi(result: MultiAgentResult) -> AgentRun:
    # Token counts cover the researchers; planner/analyst/writer calls are in llm_calls.jsonl.
    return AgentRun(
        answer=result.answer,
        sources=result.sources,
        latency_s=result.latency_s,
        input_tokens=sum(r.input_tokens for r in result.research),
        output_tokens=sum(r.output_tokens for r in result.research),
        tool_calls=sum(r.tool_call_count for r in result.research),
    )


class AgentQuestionResult(BaseModel):
    question: str
    expected_ids: list[str]
    runs: list[AgentRun]
    source_recall: float     # share of runs whose tools surfaced an expected paper
    citation_rate: float     # share of runs whose answer cites an expected paper
    answer_consistency: float  # mean pairwise cosine similarity of answer embeddings
    source_consistency: float  # mean pairwise Jaccard similarity of source sets
    latency_mean_s: float


class AgentEvalSummary(BaseModel):
    n_questions: int
    n_runs: int
    n_errors: int
    source_recall: float
    citation_rate: float
    answer_consistency: float
    source_consistency: float
    latency_p50_s: float
    latency_p95_s: float
    mean_input_tokens: float
    mean_output_tokens: float
    mean_tool_calls: float


class AgentEvalReport(BaseModel):
    mode: str
    runs_per_question: int
    overall: AgentEvalSummary
    questions: list[AgentQuestionResult]


def _cites(answer: str, arxiv_ids: Sequence[str]) -> bool:
    return any(aid in answer for aid in arxiv_ids)


def _score_question(ex: AgentExample, runs: list[AgentRun], embed_fn: EmbedFn | None) -> AgentQuestionResult:
    ok = [r for r in runs if r.error is None]
    expected = set(ex.expected_ids)

    if expected and ok:
        source_recall = mean([1.0 if expected & set(r.sources) else 0.0 for r in ok])
        citation_rate = mean([1.0 if _cites(r.answer, ex.expected_ids) else 0.0 for r in ok])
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

    return AgentQuestionResult(
        question=ex.question,
        expected_ids=ex.expected_ids,
        runs=runs,
        source_recall=source_recall,
        citation_rate=citation_rate,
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
) -> AgentEvalReport:
    """Run each question ``runs_per_question`` times and score the outcomes.

    A run that raises is recorded with its error and excluded from quality metrics.
    """
    questions: list[AgentQuestionResult] = []
    for ex in examples:
        runs: list[AgentRun] = []
        for _ in range(runs_per_question):
            try:
                runs.append(runner(ex.question))
            except Exception as exc:  # noqa: BLE001 — record and continue the eval
                runs.append(AgentRun(error=f"{type(exc).__name__}: {exc}"))
        questions.append(_score_question(ex, runs, embed_fn))

    all_runs = [r for q in questions for r in q.runs]
    ok_runs = [r for r in all_runs if r.error is None]
    latencies = [r.latency_s for r in ok_runs]
    overall = AgentEvalSummary(
        n_questions=len(questions),
        n_runs=len(all_runs),
        n_errors=len(all_runs) - len(ok_runs),
        source_recall=mean([q.source_recall for q in questions]),
        citation_rate=mean([q.citation_rate for q in questions]),
        answer_consistency=mean([q.answer_consistency for q in questions]),
        source_consistency=mean([q.source_consistency for q in questions]),
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
        mean_input_tokens=mean([float(r.input_tokens) for r in ok_runs]),
        mean_output_tokens=mean([float(r.output_tokens) for r in ok_runs]),
        mean_tool_calls=mean([float(r.tool_calls) for r in ok_runs]),
    )
    return AgentEvalReport(mode=mode, runs_per_question=runs_per_question, overall=overall, questions=questions)
