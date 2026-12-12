# 🤖 Agentic Research Assistant

> Multi-agent LLM system with RAG, hybrid search, and evaluation over arXiv ML papers.

A research assistant that retrieves relevant papers from a 100-paper arXiv corpus and coordinates multiple LLM agents to synthesize answers — built with a focus on evaluation, observability, and production-readiness patterns.

---

## 📊 Status

| Phase | Component | Status |
|-------|-----------|--------|
| 0 | Setup & infrastructure | ✅ Done |
| 1 | LLM client with retries & structured outputs | ✅ Done |
| 2 | RAG pipeline (ingestion → chunking → hybrid search) | ✅ Done |
| 3 | Single agent with tool calling | ✅ Done |
| 4 | Multi-agent coordinator / researcher / analyst / writer | ✅ Done |
| 5 | Eval harness (precision@k, latency, consistency) | ✅ Done |
| 6 | Streamlit dashboard | ✅ Done |

---

## ✨ What's working today

- 📥 **Ingestion** — 100 latest arXiv `cs.LG` papers downloaded with idempotent skip logic
- 📄 **Parsing** — PDF → structured JSON with section detection (Abstract, Introduction, Methods, Results, Conclusion, References)
- ✂️ **Chunking** — Two configurable strategies: fixed-size token windows and a semantic cascade (section → paragraph → fixed fallback)
- 🔍 **Hybrid search** — Dense (fastembed, `all-MiniLM-L6-v2`, 384-dim) + sparse (BM25), min-max normalized within retrieval pool, alpha-weighted combination
- 🗄️ **Vector store** — Local Qdrant collection of **5,068 chunks**
- 🔁 **LLM client** — Anthropic SDK wrapper with retries (tenacity, exponential backoff), Pydantic-validated structured outputs with self-correcting retry loop, JSONL tracing
- 🤖 **Single agent** — Manual tool-use loop over three tools (`search_papers`, `get_paper_metadata`, `get_paper_section`), parallel tool calls answered in one turn, a tool-call budget that forces a final cited answer, JSONL run traces
- 👥 **Multi-agent pipeline** — Coordinator plans sub-questions (Pydantic-validated) → researchers run concurrently with `asyncio` → analyst extracts findings, agreements, conflicts and gaps → writer produces the cited answer
- 📏 **Eval harness** — Retrieval precision@k / recall@k / hit@k / MRR / latency p50-p95 with an alpha sweep; agent source recall, citation rate, latency, and run-to-run consistency (answer-embedding cosine + source-set Jaccard)
- 📊 **Dashboard** — Streamlit app to ask questions, explore retrieval scores, inspect traces, compare eval runs, and rate answers (human review)
- 🧪 **Tests** — 72 offline tests (mocked LLM) covering retry logic, schema validation, hybrid scoring, the agent loop, the multi-agent pipeline, eval metrics, and a dashboard smoke test

---

## 🛠️ Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.11+ |
| LLM | Anthropic Claude (Sonnet 4.6) |
| Package manager | [`uv`](https://docs.astral.sh/uv/) |
| Vector store | [Qdrant](https://qdrant.tech) (local, on-disk) |
| Embeddings | [fastembed](https://qdrant.github.io/fastembed/) (ONNX runtime, `all-MiniLM-L6-v2`) |
| Sparse search | `rank_bm25` |
| Validation | Pydantic |
| Retries | tenacity |
| Tests | pytest |
| Dashboard | Streamlit |

---

## 📁 Project structure

```
src/
  llm/      Anthropic SDK wrapper — retries, structured outputs, tracing
  rag/      Ingestion, parsing, chunking, indexing, hybrid search
  agents/   Tools, single agent loop, multi-agent pipeline, tracing
  evals/    Datasets, metrics, retrieval + agent evals, results storage
dashboard/  Streamlit UI: ask, retrieval explorer, traces, evals, human review
evals/results/  Saved eval reports + human reviews (git-ignored)
data/
  raw/      Downloaded PDFs + metadata.jsonl (git-ignored)
  parsed/   Section-extracted JSON (git-ignored)
tests/      pytest tests mirroring src/ layout
traces/     Runtime agent traces (git-ignored)
```

---

## 🚀 Setup

```bash
# Clone
git clone https://github.com/Mahika-raj/agentic-research-assistant.git
cd agentic-research-assistant

# Install dependencies
uv sync

# Add your Anthropic API key (only needed for Phase 3+ agents)
cp .env.example .env
# then edit .env and add ANTHROPIC_API_KEY=sk-ant-...
```

---

## 🔧 Usage

### Build the RAG index (no API key required)

```bash
# 1. Download 100 papers from arXiv cs.LG
uv run python -m src.rag.ingest --limit 100 --category cs.LG

# 2. Parse PDFs into structured JSON
uv run python -m src.rag.parse

# 3. Chunk + embed + index into Qdrant
uv run python -m src.rag.index build --strategy semantic
```

### Search the corpus

```python
from src.rag.search import search

results = search("attention mechanism transformer", k=5, alpha=0.5)
for r in results:
    print(r.arxiv_id, round(r.score, 3), r.text[:100])
```

`alpha=1.0` is pure dense, `alpha=0.0` is pure sparse, `alpha=0.5` is balanced.

### Ask a question (needs `ANTHROPIC_API_KEY`)

```bash
# Single agent
uv run python -m src.agents.run "How do recent papers defend against malicious fine-tuning?" -v

# Multi-agent pipeline (coordinator → parallel researchers → analyst → writer)
uv run python -m src.agents.run --mode multi "Compare recent approaches to video generation" -v
```

Every run is appended to `traces/agent_runs.jsonl`; every LLM call to `traces/llm_calls.jsonl`.

### Run evals

```bash
# Retrieval: alpha sweep over a known-item query set (no API key needed)
uv run python -m src.evals.run

# Retrieval at one alpha, or against your own gold set ({"query": ..., "relevant_ids": [...]} per line)
uv run python -m src.evals.run retrieval --alpha 0.5 --k 10
uv run python -m src.evals.run retrieval --dataset my_gold.jsonl

# Agent quality, latency and consistency (calls the API: questions × runs agent runs)
uv run python -m src.evals.run agent --mode single --n-questions 5 --runs 3
```

Reports are saved as JSON in `evals/results/`.

Retrieval baseline (100 known-item queries, k = 5):

| alpha | P@5 | Hit@5 | MRR |
|------:|----:|------:|----:|
| 0.00 (BM25) | 0.954 | 1.000 | 1.000 |
| 0.25 | 0.960 | 1.000 | 1.000 |
| 0.50 | 0.934 | 1.000 | 0.993 |
| 0.75 | 0.906 | 0.990 | 0.978 |
| 1.00 (dense) | 0.856 | 0.970 | 0.956 |

Known-item queries are built from each paper's title or a sentence of its abstract, so they share exact wording with the paper and favour BM25. A hand-labelled topical gold set would test retrieval more realistically.

### Dashboard

```bash
uv run streamlit run dashboard/app.py
```

Tabs: **Ask** (single or multi-agent, with tool-call steps), **Retrieval explorer** (combined, dense and BM25 scores per chunk), **Traces**, **Evals** (alpha sweep chart, run-vs-run comparison, agent metrics) and **Human review** (rate eval answers 1–5, saved to `evals/results/human_reviews.jsonl`). Everything except Ask works without an API key.

### Run tests

```bash
uv run pytest
```

72 tests, all passing, no API key needed.

---

## 🎯 Design decisions

A few choices worth calling out:

- **fastembed over sentence-transformers** — Avoids the PyTorch dependency, which had no Python 3.13 macOS wheel at build time. fastembed uses ONNX runtime and produces identical 384-dim vectors from the same model.
- **Independent min-max normalization for hybrid scoring** — Dense and sparse scores live on incomparable scales. Normalizing within each retrieval pool before alpha-weighting yields stable combined rankings.
- **Two chunking strategies behind a config dataclass** — Lets the eval harness (Phase 5) compare them empirically rather than picking one upfront.
- **JSONL tracing from day one** — Every LLM call and every agent turn writes a line. Makes the future dashboard trivial — it just reads the log files.
- **Mocked tests for the LLM client** — Tests verify retry behavior, schema validation, and tracing without hitting the API. Fast, deterministic, and free to run.
- **Manual agent loop over the Messages API** — The loop lives in `src/agents/agent.py` rather than an SDK runner, so every step, tool call and token count is captured in traces and the tool budget can force a final answer.
- **Serialized searches, parallel researchers** — The local Qdrant store allows one open client per process, so the search client is cached and searches are guarded by a lock; researchers still run concurrently through the LLM-bound part of their work.

---

## 🗺️ Roadmap

- [x] **Phase 3** — Single agent with tool-calling loop (`search_papers`, `get_paper_metadata`, `get_paper_section`)
- [x] **Phase 4** — Coordinator → parallel researchers → analyst → writer pipeline using asyncio
- [x] **Phase 5** — Eval harness with precision@k, MRR, latency p50/p95, consistency via embedding similarity, plus a Streamlit-based human review UI
- [x] **Phase 6** — Streamlit dashboard with trace viewer, run comparison, and interactive retrieval explorer
- [ ] Hand-labelled topical gold set for retrieval evals
- [ ] Push a deployable demo (small VPS or Hugging Face Space)

---

## 📚 References

- [arxiv Python package](https://pypi.org/project/arxiv/) — paper fetching
- [Qdrant docs](https://qdrant.tech/documentation/) — vector store
- [fastembed](https://qdrant.github.io/fastembed/) — ONNX embeddings
- [Anthropic API docs](https://docs.claude.com/en/api/overview) — LLM

---

🛠️ Built with [Claude Code](https://claude.com/claude-code).
