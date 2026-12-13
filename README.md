# 🤖 Agentic Research Assistant

> Multi-agent LLM system with RAG, hybrid search, and evaluation over arXiv ML papers.

**🌐 Live demo: [research-assistant-mahika.streamlit.app](https://research-assistant-mahika.streamlit.app)**: explore retrieval scores, agent traces and eval results in the browser. Asking new questions calls a paid API, so the Ask tab needs a demo password; every other tab is open.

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
| + | Verifier agent (claim-level fact-checking) and topical gold set | ✅ Done |
| + | Hosted demo on Streamlit Community Cloud ([live](https://research-assistant-mahika.streamlit.app)) | ✅ Done |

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
- 📏 **Eval harness** — Retrieval precision@k / recall@k / hit@k / MRR / latency p50-p95 with an alpha sweep; agent source recall, citation rate, latency, run-to-run consistency (answer-embedding cosine + source-set Jaccard), faithfulness and unsupported-claim rate from the verifier, correct / false abstention from an LLM judge, and two ablations: single agent vs team on the same questions, and the verifier switched off vs on
- 🔎 **Verifier agent** — Runs on a different, stronger model than the writer (Claude Opus 5.5 checking Claude Sonnet 4.6) so it doesn't share the writer's blind spots. Splits an answer into atomic claims, gathers evidence from the cited papers only (abstract, top chunks, and the text around every number a claim states), judges each claim in one call with a word-for-word quote, checks in code that each quote really occurs in the evidence, and rewrites unsupported or overreaching claims
- 🏷️ **Topical gold set** — 70 LLM-drafted questions (64 answerable with labelled relevant papers, 6 the corpus cannot answer) in `evals/datasets/topical_gold.jsonl`
- 📊 **Dashboard** — Streamlit app to ask questions, explore retrieval scores, inspect traces, compare eval runs, and rate answers (human review)
- 🧪 **Tests** — 95 offline tests (mocked LLM) covering retry logic, schema validation, hybrid scoring, the agent loop, the multi-agent pipeline, the verifier, gold-set building, eval metrics, and a dashboard smoke test

---

## 🛠️ Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.11+ |
| LLM | Anthropic Claude: Sonnet 4.6 writes the answers, Opus 5.5 checks them |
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
git clone https://github.com/Mahika-raj/Agentic-Research-Assistant.git
cd Agentic-Research-Assistant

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

# Fact-check the answer with the verifier agent (prints a per-claim verdict table)
uv run python -m src.agents.run --verify -v "How do recent papers defend against malicious fine-tuning?"

# Writer and checker models are set separately
uv run python -m src.agents.run --verify --model claude-sonnet-4-6 --verifier-model claude-opus-5-5 "..."
```

Every run is appended to `traces/agent_runs.jsonl`; every LLM call to `traces/llm_calls.jsonl`.

### Run evals

```bash
# Retrieval: alpha sweep over a known-item query set (no API key needed)
uv run python -m src.evals.run

# Retrieval at one alpha, or against your own gold set ({"query": ..., "relevant_ids": [...]} per line)
uv run python -m src.evals.run retrieval --alpha 0.5 --k 10
uv run python -m src.evals.run retrieval --dataset my_gold.jsonl
uv run python -m src.evals.run retrieval --gold evals/datasets/topical_gold.jsonl

# Build (or rebuild) the topical gold set with the LLM (calls the API)
uv run python -m src.evals.build_gold --n-topical 70 --n-unanswerable 6

# Agent quality, faithfulness, abstention, latency and consistency (calls the API)
uv run python -m src.evals.run agent --mode single --gold evals/datasets/topical_gold.jsonl \
    --n-questions 8 --n-unanswerable 4 --runs 2 --temperature -1 --verify --judge-abstention

# Ablation: single agent vs team on the same questions (run once per mode)
uv run python -m src.evals.run agent --mode single --dataset evals/datasets/mode_comparison.jsonl \
    --runs 1 --no-consistency --verify
uv run python -m src.evals.run agent --mode multi --dataset evals/datasets/mode_comparison.jsonl \
    --runs 1 --no-consistency --verify

# Ablation: verifier off vs on. Rewrites the verified drafts of a saved agent run, then a
# judge model that wrote neither version scores both
uv run python -m src.evals.verifier_ablation evals/results/<agent run>.json \
    --fixer-model claude-opus-5-5 --judge-model claude-sonnet-5-5
```

`--temperature -1` uses the API default so repeated runs actually vary; `--verify` runs the verifier on the first run of each answerable question (`--verify-runs` to change).

Reports are saved as JSON in `evals/results/`.

Retrieval baseline (100 known-item queries, k = 5):

| alpha | P@5 | Hit@5 | MRR |
|------:|----:|------:|----:|
| 0.00 (BM25) | 0.954 | 1.000 | 1.000 |
| 0.25 | 0.960 | 1.000 | 1.000 |
| 0.50 | 0.934 | 1.000 | 0.993 |
| 0.75 | 0.906 | 0.990 | 0.978 |
| 1.00 (dense) | 0.856 | 0.970 | 0.956 |

Known-item queries are built from each paper's title or a sentence of its abstract, so they share exact wording with the paper and favour BM25. The topical gold set uses questions written without method names:

| alpha | P@5 | Hit@5 | MRR |
|------:|----:|------:|----:|
| 0.00 (BM25) | 0.984 | 1.000 | 1.000 |
| 0.50 | 0.981 | 1.000 | 1.000 |
| 1.00 (dense) | 0.931 | 1.000 | 0.980 |

Retrieval is close to saturated on this 100-paper corpus; dense-only is consistently worst.

Agent eval (single agent, 8 answerable + 4 unanswerable questions, 2 runs each at default temperature):

| Metric | Result |
|---|---:|
| Source recall / citation rate | 1.00 / 1.00 |
| Correct abstention / false abstention | 1.00 / 0.00 |
| Faithfulness (claims fully supported) | 0.77 (144 of 188) |
| Unsupported claims | 1% (2 of 188) |
| Answer / source consistency | 0.88 / 0.57 |
| Latency p50 / p95 | 60 s / 93 s |

The remaining 22% of claims are "partially supported": overreach such as a dropped qualifier or an added mechanism, which the verifier's rewrite narrows. These numbers come from a Sonnet 4.6 checker. Re-checking the same 8 answers with the independent Opus 5.5 checker (now the default) gives 0.70 fully supported and 2.1% unsupported (4 of 194): the same-model checker was more lenient. The gold set is LLM-labelled and the sample is small, so treat these as indicative.

#### Ablations

**Single agent vs team.** The same 3 questions (2 broad, 1 narrow, in `evals/datasets/mode_comparison.jsonl`; expected papers chosen from titles before running), one run each, every answer graded by the Opus 5.5 checker:

| | Single agent | Team |
|---|---:|---:|
| Expected papers cited | 10 / 10 | 10 / 10 |
| Faithfulness (claims fully supported) | **0.87** | 0.59 |
| Unsupported claims | 1.3% (1 of 75) | 7.5% (5 of 67) |
| Latency p50 | 63 s | 141 s |
| Writer cost, 3 questions | $0.70 | $2.92 |

The team found the same papers but was slower, about 4x the cost, and less faithful on all three questions; on the narrow one it also pulled in off-topic papers. A likely cause is that every hand-off (researcher → analyst → writer) is a summary of a summary, so claims drift from the source text. The corpus is small (at most about 5 papers per topic), so there is little breadth for the team to win on. Three questions is a first look, not a verdict; the single agent stays the default.

**Verifier off vs on.** The 8 verified drafts from the agent eval above, rewritten by the Opus 5.5 verifier, with both versions scored by Claude Sonnet 5.5, a judge that wrote neither:

| | Verifier off | Verifier on |
|---|---:|---:|
| Faithfulness (claims fully supported) | 0.76 | **0.88** |
| Unsupported claims | 3 of 163 | **0 of 171** |
| Partially supported claims | 37 | 21 |
| Words per answer | 1,233 | 1,050 |

Every one of the 8 answers improved. The claim count went up rather than down, so the gain does not come from deleting claims: the rewrite narrows overreach, which also makes answers about 15% shorter. A different judge gives a different baseline (Opus scored the same drafts 0.70), so compare numbers from the same judge only.

### Dashboard

```bash
uv run streamlit run dashboard/app.py
```

Tabs: **Ask** (single or multi-agent, with tool-call steps), **Retrieval** (combined, dense and BM25 scores per chunk), **Traces**, **Evals** (alpha sweep chart, run-vs-run comparison, agent metrics, ablation charts) and **Review** (rate eval answers 1–5, saved to `evals/results/human_reviews.jsonl`). Everything except Ask works without an API key.

**Hosted version:** [research-assistant-mahika.streamlit.app](https://research-assistant-mahika.streamlit.app). When the `APP_PASSWORD` secret is set (as it is on the hosted app), the dashboard runs in demo mode: the writer and checker models and the data paths are fixed, Traces and Evals read a committed snapshot of real runs in `demo/`, and Ask is unlocked only with the password, because every question spends API credit.

### Run tests

```bash
uv run pytest
```

95 tests, all passing, no API key needed.

---

## 🎯 Design decisions

A few choices worth calling out:

- **fastembed over sentence-transformers** — Avoids the PyTorch dependency, which had no Python 3.13 macOS wheel at build time. fastembed uses ONNX runtime and produces identical 384-dim vectors from the same model.
- **Independent min-max normalization for hybrid scoring** — Dense and sparse scores live on incomparable scales. Normalizing within each retrieval pool before alpha-weighting yields stable combined rankings.
- **Two chunking strategies behind a config dataclass** — Lets the eval harness (Phase 5) compare them empirically rather than picking one upfront.
- **JSONL tracing from day one** — Every LLM call and every agent turn writes a line. That made the dashboard simple: it just reads the log files.
- **Mocked tests for the LLM client** — Tests verify retry behavior, schema validation, and tracing without hitting the API. Fast, deterministic, and free to run.
- **Manual agent loop over the Messages API** — The loop lives in `src/agents/agent.py` rather than an SDK runner, so every step, tool call and token count is captured in traces and the tool budget can force a final answer.
- **Verifier as a separate agent on a separate model** — The writer (Sonnet 4.6) and checker (Opus 5.5) are different models, so a mistake the writer is prone to is less likely to be waved through by a judge with the same tendencies. The checker sees only the cited papers' text, never the writer's reasoning, and a deterministic n-gram check confirms the judge's quotes exist (tolerant of PDF spacing noise), so it cannot invent support.
- **Single agent by default** — On the same questions the team mode found the same papers but was slower, costlier and less faithful (see Ablations), so the dashboard and evals default to the single agent.
- **Serialized searches, parallel researchers** — The local Qdrant store allows one open client per process, so the search client is cached and searches are guarded by a lock; researchers still run concurrently through the LLM-bound part of their work.

---

## 🗺️ Roadmap

- [x] **Phase 3** — Single agent with tool-calling loop (`search_papers`, `get_paper_metadata`, `get_paper_section`)
- [x] **Phase 4** — Coordinator → parallel researchers → analyst → writer pipeline using asyncio
- [x] **Phase 5** — Eval harness with precision@k, MRR, latency p50/p95, consistency via embedding similarity, plus a Streamlit-based human review UI
- [x] **Phase 6** — Streamlit dashboard with trace viewer, run comparison, and interactive retrieval explorer
- [x] Topical gold set (LLM-labelled) with unanswerable questions for abstention
- [x] Verifier agent for claim-level faithfulness
- [x] Ablations: single agent vs team, verifier off vs on
- [ ] Repeat the single vs team comparison on more questions and a larger corpus
- [ ] Hand-check the gold set and a sample of verifier verdicts
- [ ] Grow the corpus to 1,000+ papers with overlapping topics
- [x] Deploy a hosted demo ([Streamlit Community Cloud](https://research-assistant-mahika.streamlit.app))

---

## 📚 References

- [arxiv Python package](https://pypi.org/project/arxiv/) — paper fetching
- [Qdrant docs](https://qdrant.tech/documentation/) — vector store
- [fastembed](https://qdrant.github.io/fastembed/) — ONNX embeddings
- [Anthropic API docs](https://docs.claude.com/en/api/overview) — LLM
