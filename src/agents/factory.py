"""Wire LLM client, RAG search and paper store into ready-to-run agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agents.agent import ResearchAgent
from src.agents.multi_agent import MultiAgentOrchestrator
from src.agents.tools import PaperStore, ResearchTools, SearchFn
from src.agents.tracing import TraceWriter
from src.agents.verifier import Verifier
from src.llm.client import LLMClient


@dataclass
class AgentConfig:
    model: str = "claude-sonnet-4-6"  # the writer: single agent and every multi-agent role
    # The checker runs on a different, stronger model so it does not share the writer's blind spots.
    verifier_model: str = "claude-opus-5-5"
    max_tokens: int = 4096
    temperature: float | None = 0.0  # None = API default (1.0); used to measure run-to-run variation
    max_iterations: int = 8
    search_k: int = 5
    alpha: float = 0.5
    max_sub_questions: int = 3
    max_concurrency: int = 3
    verify: bool = False
    evidence_k: int = 3
    metadata_path: Path = field(default_factory=lambda: Path("data/raw/metadata.jsonl"))
    parsed_dir: Path = field(default_factory=lambda: Path("data/parsed"))
    traces_dir: Path = field(default_factory=lambda: Path("traces"))


def _default_search() -> SearchFn:
    # Imported lazily so building agents in tests doesn't load fastembed/Qdrant.
    from src.rag.search import search

    return search


def build_tools(config: AgentConfig, search_fn: SearchFn | None = None) -> ResearchTools:
    store = PaperStore(metadata_path=config.metadata_path, parsed_dir=config.parsed_dir)
    return ResearchTools(
        search_fn=search_fn or _default_search(),
        store=store,
        default_k=config.search_k,
        alpha=config.alpha,
    )


def build_llm(config: AgentConfig) -> LLMClient:
    return LLMClient(
        model=config.model,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        traces_dir=config.traces_dir,
    )


# Models that still accept sampling parameters; newer models (Claude Opus 5.5, Sonnet 5.5,
# Fable 5.x, ...) reject `temperature` and always think, so they need room for thinking tokens.
SAMPLING_MODELS = {"claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5"}
# Models whose code should opt into server-side refusal fallbacks.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}


def verifier_llm_settings(model: str) -> dict[str, Any]:
    if model in SAMPLING_MODELS:
        # Temperature 0 keeps verdicts repeatable even when the agents run hotter.
        return {"model": model, "max_tokens": 8192, "temperature": 0.0}
    return {
        "model": model,
        "max_tokens": 16000,  # thinking counts toward max_tokens
        "temperature": None,
        "effort": "medium",
        "fallbacks": model in FALLBACK_MODELS,
    }


def build_verifier(
    config: AgentConfig,
    llm: LLMClient | None = None,
    search_fn: SearchFn | None = None,
) -> Verifier:
    judge_llm = llm or LLMClient(traces_dir=config.traces_dir, **verifier_llm_settings(config.verifier_model))
    return Verifier(
        llm=judge_llm,
        search_fn=search_fn or _default_search(),
        store=PaperStore(metadata_path=config.metadata_path, parsed_dir=config.parsed_dir),
        evidence_k=config.evidence_k,
        alpha=config.alpha,
    )


def build_single_agent(
    config: AgentConfig,
    llm: LLMClient | None = None,
    search_fn: SearchFn | None = None,
) -> ResearchAgent:
    llm = llm or build_llm(config)
    return ResearchAgent(
        llm=llm,
        tools=build_tools(config, search_fn),
        max_iterations=config.max_iterations,
        tracer=TraceWriter(config.traces_dir),
    )


def build_multi_agent(
    config: AgentConfig,
    llm: LLMClient | None = None,
    search_fn: SearchFn | None = None,
) -> MultiAgentOrchestrator:
    llm = llm or build_llm(config)
    researcher = build_single_agent(config, llm=llm, search_fn=search_fn)
    return MultiAgentOrchestrator(
        llm=llm,
        researcher=researcher,
        max_sub_questions=config.max_sub_questions,
        max_concurrency=config.max_concurrency,
        tracer=TraceWriter(config.traces_dir),
        verifier=build_verifier(config, search_fn=search_fn) if config.verify else None,
    )
