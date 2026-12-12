"""Single research agent: a manual tool-use loop over the RAG tools."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.agents.tools import ResearchTools
from src.agents.tracing import TraceWriter
from src.llm.client import LLMClient

DEFAULT_SYSTEM_PROMPT = """\
You are a research assistant answering questions about a corpus of about 100 recent \
arXiv machine-learning papers. The corpus is only reachable through your tools, and \
it is the only source you should rely on for claims about specific papers.

Search the corpus, read the relevant sections of the most promising papers, then \
answer. Cite every claim drawn from a paper with its arXiv id in square brackets, \
e.g. [2605.14605]. If the corpus does not contain the answer, say so plainly rather \
than filling the gap from general knowledge."""

FINAL_ANSWER_NUDGE = (
    "You have reached the tool-call limit. Answer the question now using only what "
    "you have already found, citing arXiv ids."
)


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool
    latency_s: float


@dataclass
class AgentStep:
    iteration: int
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class AgentResult:
    run_id: str
    question: str
    answer: str
    steps: list[AgentStep]
    sources: list[str]          # arxiv ids the agent's tools returned, in first-seen order
    stop_reason: str            # end_turn | max_iterations | max_tokens | refusal | ...
    input_tokens: int
    output_tokens: int
    latency_s: float

    @property
    def tool_call_count(self) -> int:
        return sum(len(s.tool_calls) for s in self.steps)


def _text_of(content: list[Any]) -> str:
    return "\n".join(b.text for b in content if getattr(b, "type", None) == "text").strip()


class ResearchAgent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ResearchTools,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 8,
        tracer: TraceWriter | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._system = system_prompt
        self._max_iterations = max_iterations
        self._tracer = tracer

    def run(self, question: str, trace: bool = True) -> AgentResult:
        run_id = uuid.uuid4().hex[:12]
        start = time.monotonic()
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        steps: list[AgentStep] = []
        sources: dict[str, None] = {}  # ordered set
        input_tokens = 0
        output_tokens = 0
        answer = ""
        stop_reason = "max_iterations"

        for iteration in range(1, self._max_iterations + 2):
            final_turn = iteration > self._max_iterations
            if final_turn:
                # Out of tool budget: ask for an answer and disallow further tool calls.
                messages[-1]["content"].append({"type": "text", "text": FINAL_ANSWER_NUDGE})

            response = self._llm.create_message(
                messages,
                system=self._system,
                tools=self._tools.definitions,
                tool_choice={"type": "none"} if final_turn else None,
            )
            input_tokens += response.usage.input_tokens
            output_tokens += response.usage.output_tokens
            messages.append({"role": "assistant", "content": response.content})

            step = AgentStep(iteration=iteration, text=_text_of(response.content))
            steps.append(step)

            if response.stop_reason != "tool_use":
                answer = step.text
                stop_reason = "max_iterations" if final_turn else (response.stop_reason or "end_turn")
                break

            # Execute every tool call, then return all results in one user message.
            tool_results: list[dict[str, Any]] = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                t0 = time.monotonic()
                result = self._tools.execute(block.name, dict(block.input))
                step.tool_calls.append(
                    ToolCall(
                        name=block.name,
                        input=dict(block.input),
                        output=result.content,
                        is_error=result.is_error,
                        latency_s=round(time.monotonic() - t0, 4),
                    )
                )
                for aid in result.arxiv_ids:
                    sources.setdefault(aid, None)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result.content,
                        "is_error": result.is_error,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        result = AgentResult(
            run_id=run_id,
            question=question,
            answer=answer,
            steps=steps,
            sources=list(sources),
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=round(time.monotonic() - start, 4),
        )
        if trace and self._tracer is not None:
            self._tracer.write("single", run_id, result)
        return result
