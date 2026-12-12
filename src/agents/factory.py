"""Wire LLM client, RAG search and paper store into ready-to-run agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.agents.agent import ResearchAgent
from src.agents.multi_agent import MultiAgentOrchestrator
from src.agents.tools import PaperStore, ResearchTools, SearchFn
from src.agents.tracing import TraceWriter
from src.llm.client import LLMClient


@dataclass
class AgentConfig:
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    max_iterations: int = 8
    search_k: int = 5
    alpha: float = 0.5
    max_sub_questions: int = 3
    max_concurrency: int = 3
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


def build_single_agent(
    config: AgentConfig,
    llm: LLMClient | None = None,
    search_fn: SearchFn | None = None,
) -> ResearchAgent:
    llm = llm or LLMClient(model=config.model, max_tokens=config.max_tokens, traces_dir=config.traces_dir)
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
    llm = llm or LLMClient(model=config.model, max_tokens=config.max_tokens, traces_dir=config.traces_dir)
    researcher = build_single_agent(config, llm=llm, search_fn=search_fn)
    return MultiAgentOrchestrator(
        llm=llm,
        researcher=researcher,
        max_sub_questions=config.max_sub_questions,
        max_concurrency=config.max_concurrency,
        tracer=TraceWriter(config.traces_dir),
    )
