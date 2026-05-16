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
| 3 | Single agent with tool calling | 🚧 In progress |
| 4 | Multi-agent coordinator / researcher / analyst / writer | ⏳ Planned |
| 5 | Eval harness (precision@k, latency, consistency) | ⏳ Planned |
| 6 | Streamlit dashboard | ⏳ Planned |

---

## ✨ What's working today

- 📥 **Ingestion** — 100 latest arXiv `cs.LG` papers downloaded with idempotent skip logic
- 📄 **Parsing** — PDF → structured JSON with section detection (Abstract, Introduction, Methods, Results, Conclusion, References)
- ✂️ **Chunking** — Two configurable strategies: fixed-size token windows and a semantic cascade (section → paragraph → fixed fallback)
- 🔍 **Hybrid search** — Dense (fastembed, `all-MiniLM-L6-v2`, 384-dim) + sparse (BM25), min-max normalized within retrieval pool, alpha-weighted combination
- 🗄️ **Vector store** — Local Qdrant collection of **5,068 chunks**
- 🔁 **LLM client** — Anthropic SDK wrapper with retries (tenacity, exponential backoff), Pydantic-validated structured outputs with self-correcting retry loop, JSONL tracing
- 🧪 **Tests** — 22 mocked tests covering retry logic, schema validation, hybrid scoring, and edge cases (tokenizer special-token collisions, etc.)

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
| Dashboard | Streamlit (planned) |

---

## 📁 Project structure

```
src/
  llm/      Anthropic SDK wrapper — retries, structured outputs, tracing
  rag/      Ingestion, parsing, chunking, indexing, hybrid search
  agents/   Single + multi-agent orchestration (in progress)
  evals/    Eval harness for retrieval and agent quality (planned)
dashboard/  Streamlit UI for traces and metrics (planned)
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

### Run tests

```bash
uv run pytest
```

22 tests, all passing.

---

## 🎯 Design decisions

A few choices worth calling out:

- **fastembed over sentence-transformers** — Avoids the PyTorch dependency, which had no Python 3.13 macOS wheel at build time. fastembed uses ONNX runtime and produces identical 384-dim vectors from the same model.
- **Independent min-max normalization for hybrid scoring** — Dense and sparse scores live on incomparable scales. Normalizing within each retrieval pool before alpha-weighting yields stable combined rankings.
- **Two chunking strategies behind a config dataclass** — Lets the eval harness (Phase 5) compare them empirically rather than picking one upfront.
- **JSONL tracing from day one** — Every LLM call and every agent turn writes a line. Makes the future dashboard trivial — it just reads the log files.
- **Mocked tests for the LLM client** — Tests verify retry behavior, schema validation, and tracing without hitting the API. Fast, deterministic, and free to run.

---

## 🗺️ Roadmap

- [ ] **Phase 3** — Single agent with tool-calling loop (`search_papers`, `get_paper_metadata`, `get_paper_section`)
- [ ] **Phase 4** — Coordinator → parallel researchers → analyst → writer pipeline using asyncio
- [ ] **Phase 5** — Eval harness with precision@k, MRR, latency p50/p95, consistency via embedding similarity, plus a Streamlit-based human review UI
- [ ] **Phase 6** — Streamlit dashboard with trace viewer, run comparison, and interactive retrieval explorer
- [ ] Push a deployable demo (small VPS or Hugging Face Space)

---

## 📚 References

- [arxiv Python package](https://pypi.org/project/arxiv/) — paper fetching
- [Qdrant docs](https://qdrant.tech/documentation/) — vector store
- [fastembed](https://qdrant.github.io/fastembed/) — ONNX embeddings
- [Anthropic API docs](https://docs.claude.com/en/api/overview) — LLM

---

🛠️ Built with [Claude Code](https://claude.com/claude-code).
