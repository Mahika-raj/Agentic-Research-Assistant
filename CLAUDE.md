# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

An agentic AI research assistant built in Python 3.11+. The system lets users query and reason over a corpus of research documents through a conversational interface. It is built in six sequential phases, each adding a layer on top of the last:

1. **LLM client** — Anthropic SDK wrapper with retries and prompt caching
2. **RAG** — hybrid dense + sparse retrieval over Qdrant
3. **Single agent** — tool-using agent that queries the RAG pipeline
4. **Multi-agent** — orchestrator/worker architecture for complex research tasks
5. **Evals** — automated evaluation harness for retrieval and agent quality
6. **Dashboard** — Streamlit UI wiring everything together

## Stack

| Concern | Library |
|---|---|
| LLM | `anthropic` SDK |
| Vector store | `qdrant-client` (local `.qdrant/`) |
| Dense embeddings | `sentence-transformers` |
| Sparse search | `rank_bm25` |
| Validation | `pydantic` |
| Retries | `tenacity` |
| Tests | `pytest` |
| Dashboard | `streamlit` (config in `.streamlit/`) |
| Package manager | `uv` |

## Environment Setup

```bash
uv sync
cp .env.example .env   # add ANTHROPIC_API_KEY and any other keys
```

## Common Commands

```bash
# Run all tests
uv run pytest

# Run a single test file
uv run pytest tests/rag/test_retriever.py

# Run a specific test by name
uv run pytest tests/rag/test_retriever.py::test_hybrid_search

# Run the Streamlit dashboard
uv run streamlit run dashboard/app.py

# Run evals
uv run python -m src.evals.run
```

## Architecture

```
src/
  llm/      # Anthropic SDK client, retry logic (tenacity), prompt caching
  rag/      # Qdrant client, sentence-transformers embeddings, BM25, hybrid retrieval, chunking
  agents/   # Single agent (tool use + reasoning loop), multi-agent orchestrator/workers
  evals/    # Evaluation pipelines; results written to evals/results/ (git-ignored)
data/
  raw/      # Original ingested documents (git-ignored)
  parsed/   # Chunked / pre-processed versions (git-ignored)
traces/     # Runtime agent traces for post-hoc inspection (git-ignored)
dashboard/  # Streamlit front-end
tests/      # Mirrors src/ layout (tests/llm/, tests/rag/, tests/agents/, tests/evals/)
```

The RAG pipeline reads from `data/parsed/`, indexes into a local Qdrant collection, and returns hybrid (dense + BM25) results. Agents call into RAG as a tool. Traces land in `traces/` for debugging.

## Conventions

- Type hints on every function signature and variable where the type is non-obvious.
- Structured data uses `dataclasses` or Pydantic models — no raw dicts at module boundaries.
- No global state; all configuration and I/O paths are injected (constructor args or dependency injection).
- Tests mirror `src/` layout: `src/rag/retriever.py` → `tests/rag/test_retriever.py`.
