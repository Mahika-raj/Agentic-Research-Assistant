"""Multi-agent pipeline: coordinator → parallel researchers → analyst → writer."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import cast

from pydantic import BaseModel, Field

from src.agents.agent import AgentResult, ResearchAgent
from src.agents.tracing import TraceWriter
from src.agents.verifier import VerificationResult, Verifier
from src.llm.client import LLMClient

# ---------------------------------------------------------------------------
# Structured outputs exchanged between stages
# ---------------------------------------------------------------------------


class SubQuestion(BaseModel):
    question: str = Field(description="A focused question one researcher can answer from the corpus.")
    rationale: str = Field(description="Why answering it helps answer the main question.")


class ResearchPlan(BaseModel):
    sub_questions: list[SubQuestion]


class Finding(BaseModel):
    claim: str
    arxiv_ids: list[str] = Field(default_factory=list)


class AnalystReport(BaseModel):
    key_findings: list[Finding]
    agreements: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list, description="What the corpus could not answer.")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

COORDINATOR_PROMPT = """\
You coordinate a team of researchers who each search a corpus of about 100 recent \
arXiv machine-learning papers. Split the user's question into at most {max_sub} \
independent sub-questions that together cover it. Each one must be answerable on its \
own by searching the corpus. Use a single sub-question when the question is already \
narrow."""

ANALYST_PROMPT = """\
You are the analyst on a research team. You receive a question and the reports of \
researchers who each investigated one part of it. Extract the key findings with the \
arXiv ids that support them, note where papers agree or conflict, and list what the \
corpus could not answer. Use only what the reports contain."""

WRITER_PROMPT = """\
You are the writer on a research team. Write the final answer to the user's question \
from the analyst's report. Lead with the direct answer, then the supporting detail. \
Cite arXiv ids in square brackets, e.g. [2605.14605], for every claim taken from a \
paper, and state plainly anything the corpus did not cover. Use only the report."""


@dataclass
class StageTimings:
    plan_s: float = 0.0
    research_s: float = 0.0
    analysis_s: float = 0.0
    writing_s: float = 0.0
    verify_s: float = 0.0


@dataclass
class MultiAgentResult:
    run_id: str
    question: str
    plan: ResearchPlan
    research: list[AgentResult]
    analysis: AnalystReport
    answer: str
    sources: list[str]
    latency_s: float
    timings: StageTimings = field(default_factory=StageTimings)
    draft_answer: str = ""  # the writer's answer before verification
    verification: VerificationResult | None = None


class MultiAgentOrchestrator:
    """Runs the pipeline. Researchers run concurrently in worker threads.

    With a verifier, a fifth stage fact-checks the writer's answer against the cited
    papers and replaces it with the revised answer.
    """

    def __init__(
        self,
        llm: LLMClient,
        researcher: ResearchAgent,
        max_sub_questions: int = 3,
        max_concurrency: int = 3,
        tracer: TraceWriter | None = None,
        verifier: Verifier | None = None,
    ) -> None:
        self._llm = llm
        self._verifier = verifier
        self._researcher = researcher
        self._max_sub = max_sub_questions
        self._max_concurrency = max_concurrency
        self._tracer = tracer

    # -- stages ------------------------------------------------------------- #

    def plan(self, question: str) -> ResearchPlan:
        plan = cast(
            ResearchPlan,
            self._llm.complete(
                [{"role": "user", "content": question}],
                system=COORDINATOR_PROMPT.format(max_sub=self._max_sub),
                response_model=ResearchPlan,
            ),
        )
        subs = plan.sub_questions[: self._max_sub]
        if not subs:
            subs = [SubQuestion(question=question, rationale="Question used as-is.")]
        return ResearchPlan(sub_questions=subs)

    async def research(self, plan: ResearchPlan) -> list[AgentResult]:
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _one(sub: SubQuestion) -> AgentResult:
            async with semaphore:
                # Researcher runs are traced as part of the parent multi-agent run.
                return await asyncio.to_thread(self._researcher.run, sub.question, False)

        return list(await asyncio.gather(*(_one(s) for s in plan.sub_questions)))

    def analyze(self, question: str, research: list[AgentResult]) -> AnalystReport:
        reports = "\n\n".join(
            f"### Researcher {i}: {r.question}\nSources consulted: {', '.join(r.sources) or 'none'}\n\n{r.answer}"
            for i, r in enumerate(research, start=1)
        )
        content = f"Question: {question}\n\nResearcher reports:\n\n{reports}"
        return cast(
            AnalystReport,
            self._llm.complete(
                [{"role": "user", "content": content}],
                system=ANALYST_PROMPT,
                response_model=AnalystReport,
            ),
        )

    def write(self, question: str, analysis: AnalystReport) -> str:
        content = (
            f"Question: {question}\n\nAnalyst report (JSON):\n"
            f"{analysis.model_dump_json(indent=2)}"
        )
        return cast(
            str,
            self._llm.complete([{"role": "user", "content": content}], system=WRITER_PROMPT),
        )

    # -- pipeline ----------------------------------------------------------- #

    async def arun(self, question: str) -> MultiAgentResult:
        run_id = uuid.uuid4().hex[:12]
        timings = StageTimings()
        start = time.monotonic()

        t = time.monotonic()
        plan = await asyncio.to_thread(self.plan, question)
        timings.plan_s = round(time.monotonic() - t, 4)

        t = time.monotonic()
        research = await self.research(plan)
        timings.research_s = round(time.monotonic() - t, 4)

        t = time.monotonic()
        analysis = await asyncio.to_thread(self.analyze, question, research)
        timings.analysis_s = round(time.monotonic() - t, 4)

        t = time.monotonic()
        answer = await asyncio.to_thread(self.write, question, analysis)
        timings.writing_s = round(time.monotonic() - t, 4)

        draft = answer
        verification: VerificationResult | None = None
        if self._verifier is not None:
            t = time.monotonic()
            verification = await asyncio.to_thread(self._verifier.verify, question, answer)
            answer = verification.revised_answer
            timings.verify_s = round(time.monotonic() - t, 4)

        sources: dict[str, None] = {}
        for r in research:
            for aid in r.sources:
                sources.setdefault(aid, None)

        result = MultiAgentResult(
            run_id=run_id,
            question=question,
            plan=plan,
            research=research,
            analysis=analysis,
            answer=answer,
            sources=list(sources),
            latency_s=round(time.monotonic() - start, 4),
            timings=timings,
            draft_answer=draft,
            verification=verification,
        )
        if self._tracer is not None:
            self._tracer.write("multi", run_id, result)
        return result

    def run(self, question: str) -> MultiAgentResult:
        return asyncio.run(self.arun(question))
