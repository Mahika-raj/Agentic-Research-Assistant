"""Streamlit dashboard: ask questions, explore retrieval, inspect traces, compare evals, review answers.

    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import hmac
import os
import sys
from pathlib import Path
from typing import Any

# Streamlit puts dashboard/ on sys.path, not the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.agents.factory import (  # noqa: E402
    AgentConfig,
    build_multi_agent,
    build_single_agent,
    build_verifier,
)
from src.agents.tools import PaperStore  # noqa: E402
from src.agents.tracing import AGENT_TRACE_FILE, LLM_TRACE_FILE, read_jsonl  # noqa: E402
from src.evals.storage import HumanReview, ResultsStore, SavedRun  # noqa: E402

from dashboard.style import footer_html, header_html, intro_html, page_css  # noqa: E402

# Validated for the dark surface (same list as chartCategoricalColors in .streamlit/config.toml),
# assigned in fixed order.
SERIES_COLORS = ["#a96fe0", "#2fa898", "#cc8f33"]

load_dotenv(PROJECT_ROOT / ".env")
st.set_page_config(
    page_title="Agentic Research Assistant · Mahika Raj",
    page_icon=str(PROJECT_ROOT / "dashboard" / "assets" / "favicon.svg"),
    layout="wide",
    initial_sidebar_state="collapsed" if os.environ.get("APP_PASSWORD") else "auto",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading agent…")
def get_agent(mode: str, model: str, metadata: str, parsed: str, traces: str) -> Any:
    config = AgentConfig(
        model=model, metadata_path=Path(metadata), parsed_dir=Path(parsed), traces_dir=Path(traces)
    )
    return build_single_agent(config) if mode == "single" else build_multi_agent(config)


@st.cache_resource(show_spinner="Loading verifier…")
def get_verifier(verifier_model: str, metadata: str, parsed: str, traces: str) -> Any:
    config = AgentConfig(
        verifier_model=verifier_model, metadata_path=Path(metadata), parsed_dir=Path(parsed), traces_dir=Path(traces)
    )
    return build_verifier(config)


VERDICT_LABELS = {
    "supported": "Supported",
    "partially_supported": "Partially supported",
    "unsupported": "Unsupported",
    "no_citation": "No citation",
}


def show_verification(v: Any) -> None:
    st.subheader("Verifier")
    cols = st.columns(4)
    cols[0].metric("Claims checked", v.n_claims)
    cols[1].metric("Faithfulness", f"{v.faithfulness:.0%}", help="Share of claims fully supported by the cited papers")
    cols[2].metric("Not supported", v.count("unsupported") + v.count("no_citation"))
    cols[3].metric("Answer revised", "yes" if v.revised else "no")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "verdict": VERDICT_LABELS[c.verdict],
                    "claim": c.claim,
                    "cites": ", ".join(c.arxiv_ids),
                    "evidence quote": c.evidence_quote,
                    "reason": c.reason,
                }
                for c in v.verdicts
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    if v.revised:
        with st.expander("Original answer (before verification)"):
            st.markdown(v.original_answer)


@st.cache_resource
def get_store(metadata: str, parsed: str) -> PaperStore:
    return PaperStore(metadata_path=Path(metadata), parsed_dir=Path(parsed))


def run_search(query: str, k: int, alpha: float) -> list[Any]:
    from src.rag.search import search

    return search(query, k=k, alpha=alpha)


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def demo_password() -> str:
    """Set APP_PASSWORD (a hosting secret) to run as a hosted demo: settings are fixed and
    asking, which spends API credit, needs the password. Unset locally."""
    return os.environ.get("APP_PASSWORD", "")


def ask_unlocked(password: str) -> bool:
    if not password or st.session_state.get("ask_unlocked"):
        return True
    entered = st.text_input("Demo password", type="password", key="ask_password")
    if entered and hmac.compare_digest(entered.encode(), password.encode()):
        st.session_state["ask_unlocked"] = True
        return True
    if entered:
        st.error("Wrong password.")
    else:
        st.caption("Asking calls a paid API, so it needs the demo password. The other tabs are open to everyone.")
    return False


def title_of(store: PaperStore, arxiv_id: str) -> str:
    meta = store.get_metadata(arxiv_id)
    return meta.title if meta else ""


def show_sources(store: PaperStore, sources: list[str]) -> None:
    if not sources:
        st.caption("No sources.")
        return
    st.markdown("\n".join(f"- `{aid}` — {title_of(store, aid)}" for aid in sources))


def show_steps(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        calls = step.get("tool_calls", [])
        label = f"Step {step['iteration']}: " + (
            ", ".join(c["name"] for c in calls) if calls else "answer"
        )
        with st.expander(label):
            if step.get("text"):
                st.markdown(step["text"])
            for c in calls:
                st.markdown(f"**{c['name']}** `{c['input']}` · {c['latency_s']:.2f}s"
                            + (" · error" if c["is_error"] else ""))
                st.code(c["output"][:3000], language=None)


# ---------------------------------------------------------------------------
# Sidebar — all paths are configured here and passed down
# ---------------------------------------------------------------------------

DEFAULT_SETTINGS = {
    "model": AgentConfig.model,
    "verifier_model": AgentConfig.verifier_model,
    "metadata_path": "data/raw/metadata.jsonl",
    "parsed_dir": "data/parsed",
    "traces_dir": "traces",
    "results_dir": "evals/results",
}
password = demo_password()

if password:
    # Hosted demo: no settings sidebar, so visitors cannot pick a pricier model or point the
    # app at other files.
    model, verifier_model, metadata_path, parsed_dir = (
        DEFAULT_SETTINGS[k] for k in ("model", "verifier_model", "metadata_path", "parsed_dir")
    )
    # A committed snapshot of real runs, so the Traces and Evals tabs are populated.
    traces_dir, results_dir = "demo/traces", "demo/results"
else:
    with st.sidebar:
        st.header("Settings")
        model = st.text_input("Writer model", DEFAULT_SETTINGS["model"], key="model")
        verifier_model = st.text_input("Checker model", DEFAULT_SETTINGS["verifier_model"], key="verifier_model")
        metadata_path = st.text_input("Metadata file", DEFAULT_SETTINGS["metadata_path"], key="metadata_path")
        parsed_dir = st.text_input("Parsed papers dir", DEFAULT_SETTINGS["parsed_dir"], key="parsed_dir")
        traces_dir = st.text_input("Traces dir", DEFAULT_SETTINGS["traces_dir"], key="traces_dir")
        results_dir = st.text_input("Eval results dir", DEFAULT_SETTINGS["results_dir"], key="results_dir")

store = get_store(metadata_path, parsed_dir)
results = ResultsStore(results_dir)

st.html(page_css())
st.markdown(header_html(model, verifier_model), unsafe_allow_html=True)
tab_ask, tab_search, tab_traces, tab_evals, tab_review = st.tabs(
    ["Ask", "Retrieval", "Traces", "Evals", "Human review"]
)

# ---------------------------------------------------------------------------
# Ask
# ---------------------------------------------------------------------------

with tab_ask:
    st.markdown(intro_html(
        "The single agent answers in about a minute. The multi-agent pipeline splits the question across parallel "
        "researchers, then an analyst and a writer, and takes a few minutes. With fact-checking on, every cited "
        "claim is checked against its paper before the answer is shown."
    ), unsafe_allow_html=True)
    mode = st.radio("Mode", ["single", "multi"], horizontal=True,
                    format_func=lambda m: "Single agent" if m == "single" else "Multi-agent pipeline")
    question = st.text_area("Question", placeholder="How do recent papers defend against malicious fine-tuning?")
    verify = st.checkbox("Fact-check the answer with the verifier agent", value=True)
    if not has_credentials():
        st.info("Set ANTHROPIC_API_KEY in .env to ask questions. The other tabs work without it.")
    unlocked = ask_unlocked(password)
    if st.button("Ask", type="primary", disabled=not (question.strip() and has_credentials() and unlocked)):
        agent = get_agent(mode, model, metadata_path, parsed_dir, traces_dir)
        with st.spinner("Researching…"):
            result = agent.run(question.strip())
        verification = None
        if verify and result.answer:
            with st.spinner("Verifying claims against the cited papers…"):
                verification = get_verifier(verifier_model, metadata_path, parsed_dir, traces_dir).verify(
                    question.strip(), result.answer
                )
        st.markdown((verification.revised_answer if verification else result.answer) or "_No answer returned._")
        if verification is not None:
            show_verification(verification)
        st.subheader("Sources")
        show_sources(store, result.sources)

        from src.agents.tracing import to_jsonable

        data = to_jsonable(result)
        if mode == "single":
            st.caption(
                f"{result.tool_call_count} tool calls · {result.input_tokens}/{result.output_tokens} "
                f"tokens in/out · {result.latency_s:.1f}s · stop: {result.stop_reason}"
            )
            show_steps(data["steps"])
        else:
            t = result.timings
            st.caption(f"plan {t.plan_s:.1f}s · research {t.research_s:.1f}s · "
                       f"analysis {t.analysis_s:.1f}s · writing {t.writing_s:.1f}s")
            with st.expander("Research plan"):
                for sub in result.plan.sub_questions:
                    st.markdown(f"- **{sub.question}** — {sub.rationale}")
            for r in data["research"]:
                with st.expander(f"Researcher: {r['question']}"):
                    st.markdown(r["answer"])
                    show_steps(r["steps"])
            with st.expander("Analyst report"):
                st.json(data["analysis"])

# ---------------------------------------------------------------------------
# Retrieval explorer
# ---------------------------------------------------------------------------

with tab_search:
    st.markdown(intro_html(
        "Hybrid search over 5,068 chunks: BM25 and dense-embedding scores are each min-max normalised, then mixed "
        "by alpha. Move alpha to see the ranking change. This needs no API key."
    ), unsafe_allow_html=True)
    c1, c2, c3 = st.columns([4, 1, 2])
    query = c1.text_input("Query", key="search_query")
    k = c2.number_input("k", 1, 50, 10)
    alpha = c3.slider("alpha (0 = BM25 only, 1 = dense only)", 0.0, 1.0, 0.5, 0.05)
    if query.strip():
        hits = run_search(query.strip(), int(k), float(alpha))
        if not hits:
            st.warning("No results. Is the Qdrant index built? (`uv run python -m src.rag.index build`)")
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "rank": i,
                            "arxiv_id": h.arxiv_id,
                            "title": h.metadata.get("title") or title_of(store, h.arxiv_id),
                            "section": h.section,
                            "combined": round(h.score, 3),
                            "dense (raw)": round(h.dense_score, 3),
                            "bm25 (raw)": round(h.sparse_score, 3),
                        }
                        for i, h in enumerate(hits, start=1)
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            for i, h in enumerate(hits, start=1):
                with st.expander(f"{i}. {h.arxiv_id} · {h.section} · {h.score:.3f}"):
                    st.write(h.text)

# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------

with tab_traces:
    st.markdown(intro_html(
        "Every agent run and every LLM call is logged as a line of JSON. The evals read the same logs, so "
        "debugging and measurement share one source of truth."
    ), unsafe_allow_html=True)
    runs = read_jsonl(Path(traces_dir) / AGENT_TRACE_FILE)
    calls = read_jsonl(Path(traces_dir) / LLM_TRACE_FILE)

    # Verifier fact-checks are logged next to the run they checked, under the same run_id.
    checks = {r["run_id"]: r["result"] for r in runs if r["kind"] == "verification"}
    runs = [r for r in runs if r["kind"] in ("single", "multi")]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Agent runs", len(runs))
    m2.metric("LLM calls", len(calls))
    m3.metric("Input tokens", f"{sum(c['tokens']['input'] for c in calls):,}")
    m4.metric("Output tokens", f"{sum(c['tokens']['output'] for c in calls):,}")

    if calls:
        st.subheader("LLM call latency")
        lat = pd.DataFrame({"latency_s": [c["latency_s"] for c in calls]})
        # A distribution reads better than 300 calls in time order: most calls are short,
        # the long tail is the agent's answer-writing and the verifier's judge.
        st.altair_chart(
            alt.Chart(lat)
            .mark_bar(color=SERIES_COLORS[0], cornerRadiusTopLeft=4, cornerRadiusTopRight=4, binSpacing=2)
            .encode(
                x=alt.X("latency_s:Q", bin=alt.Bin(maxbins=30), title="seconds per call"),
                y=alt.Y("count():Q", title="calls"),
                tooltip=[alt.Tooltip("latency_s:Q", bin=alt.Bin(maxbins=30), title="seconds"),
                         alt.Tooltip("count():Q", title="calls")],
            )
            .properties(height=240),
            width="stretch",
        )

    if runs:
        st.subheader("Agent runs")
        table = pd.DataFrame(
            [
                {
                    "timestamp": r["timestamp"],
                    "kind": r["kind"],
                    "run_id": r["run_id"],
                    "question": r["result"]["question"],
                    "latency (s)": r["result"]["latency_s"],
                    "sources": len(r["result"]["sources"]),
                }
                for r in reversed(runs)
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        chosen = st.selectbox("Inspect run", table["run_id"].tolist())
        run = next(r for r in runs if r["run_id"] == chosen)["result"]
        st.markdown(f"**Q:** {run['question']}")
        st.markdown(run["answer"])
        show_sources(store, run["sources"])
        if chosen in checks:
            with st.expander("Verifier fact-check"):
                st.dataframe(
                    pd.DataFrame(
                        [{"verdict": VERDICT_LABELS.get(v["verdict"], v["verdict"]), "claim": v["claim"],
                          "reason": v["reason"]} for v in checks[chosen]["verdicts"]]
                    ),
                    hide_index=True, width="stretch",
                )
        if "steps" in run:
            show_steps(run["steps"])
        else:
            for r in run["research"]:
                with st.expander(f"Researcher: {r['question']}"):
                    st.markdown(r["answer"])
                    show_steps(r["steps"])
    elif not calls:
        st.info("No traces yet. Ask a question or run `uv run python -m src.agents.run \"...\"`.")

# ---------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------


def _run_label(run: SavedRun) -> str:
    return f"{run.path.name}  ({run.meta.get('n_examples', run.meta.get('mode', ''))})"


def _retrieval_rows(run: SavedRun) -> pd.DataFrame:
    reports = run.report if isinstance(run.report, list) else [run.report]
    return pd.DataFrame(
        [
            {
                "alpha": rep["alpha"],
                "P@k": rep["overall"]["precision_at_k"],
                "Hit@k": rep["overall"]["hit_at_k"],
                "MRR": rep["overall"]["mrr"],
                "R@k": rep["overall"]["recall_at_k"],
                "p50 ms": rep["overall"]["latency_p50_s"] * 1000,
                "p95 ms": rep["overall"]["latency_p95_s"] * 1000,
            }
            for rep in reports
        ]
    )


with tab_evals:
    st.markdown(intro_html(
        "Retrieval quality across alpha, and agent quality on a 70-question gold set that includes questions the "
        "papers cannot answer. Faithfulness is the share of claims the verifier found fully supported."
    ), unsafe_allow_html=True)
    retrieval_runs = results.list_runs("retrieval_sweep") + results.list_runs("retrieval")
    agent_runs = results.list_runs("agent")
    if not retrieval_runs and not agent_runs:
        st.info("No eval results yet. Run `uv run python -m src.evals.run`.")

    if retrieval_runs:
        st.subheader("Retrieval")
        chosen = st.selectbox("Run", retrieval_runs, format_func=_run_label, key="ret_run")
        df = _retrieval_rows(chosen)
        st.caption(f"k = {chosen.meta.get('k')} · dataset = {chosen.meta.get('dataset')}")
        if len(df) > 1:
            metrics = ["P@k", "Hit@k", "MRR"]
            long = df.melt(id_vars="alpha", value_vars=metrics, var_name="metric", value_name="score")
            # Zoom the y-axis to the data: every score sits between about 0.85 and 1.0.
            low = max(0.0, round(float(long["score"].min()) - 0.05, 2))
            st.altair_chart(
                alt.Chart(long)
                .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True))
                .encode(
                    x=alt.X("alpha:Q", title="alpha (0 = BM25 only, 1 = dense only)",
                            axis=alt.Axis(values=sorted(df["alpha"].unique().tolist()), format=".2f")),
                    y=alt.Y("score:Q", scale=alt.Scale(domain=[low, 1.0]), title=None),
                    color=alt.Color("metric:N", scale=alt.Scale(domain=metrics, range=SERIES_COLORS),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["metric:N", "alpha:Q", alt.Tooltip("score:Q", format=".3f")],
                )
                .properties(height=280),
                width="stretch",
            )
        st.dataframe(df.round(3), hide_index=True, width="stretch")

        if len(retrieval_runs) > 1:
            with st.expander("Compare two runs"):
                a_run = st.selectbox("Run A", retrieval_runs, format_func=_run_label, key="cmp_a")
                b_run = st.selectbox("Run B", retrieval_runs, index=1, format_func=_run_label, key="cmp_b")
                merged = _retrieval_rows(a_run).merge(
                    _retrieval_rows(b_run), on="alpha", suffixes=(" A", " B")
                )
                for metric in ("P@k", "Hit@k", "MRR"):
                    merged[f"Δ {metric}"] = merged[f"{metric} B"] - merged[f"{metric} A"]
                st.dataframe(merged.round(3), hide_index=True, width="stretch")

    if agent_runs:
        st.subheader("Agent")
        chosen_agent = st.selectbox("Run", agent_runs, format_func=_run_label, key="agent_run")
        rep = chosen_agent.report
        s = rep["overall"]
        st.caption(f"mode = {rep['mode']} · {s['n_questions']} questions × {rep['runs_per_question']} runs · "
                   f"temperature = {chosen_agent.meta.get('temperature', 0.0)} · dataset = {chosen_agent.meta.get('dataset')}")
        if chosen_agent.meta.get("note"):
            st.caption(f"Note: {chosen_agent.meta['note']}")
        cols = st.columns(5)
        cols[0].metric("Source recall", f"{s['source_recall']:.2f}", help="Answerable questions where the agent found an expected paper")
        cols[1].metric("Citation rate", f"{s['citation_rate']:.2f}", help="Answerable questions where the answer cites an expected paper")
        cols[2].metric("Answer consistency", f"{s['answer_consistency']:.2f}")
        cols[3].metric("Latency p50 / p95", f"{s['latency_p50_s']:.1f}s / {s['latency_p95_s']:.1f}s")
        cols[4].metric("Errors", f"{s['n_errors']} / {s['n_runs']}")
        if s.get("faithfulness") is not None or s.get("correct_abstention_rate") is not None:
            cols = st.columns(5)
            if s.get("faithfulness") is not None:
                cols[0].metric("Faithfulness", f"{s['faithfulness']:.2f}", help="Share of claims fully supported by the cited papers")
                cols[1].metric("Unsupported claims", f"{s['unsupported_claim_rate']:.1%}")
                cols[2].metric("Answers revised", f"{s['revised_rate']:.0%}", help=f"{s['n_verified']} verified runs")
            if s.get("correct_abstention_rate") is not None:
                cols[3].metric("Correct abstention", f"{s['correct_abstention_rate']:.0%}", help="Unanswerable questions where the agent said so")
            if s.get("false_abstention_rate") is not None:
                cols[4].metric("False abstention", f"{s['false_abstention_rate']:.0%}", help="Answerable questions where it wrongly gave up")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "question": q["question"],
                        "expected": ", ".join(q["expected_ids"]),
                        "source recall": q["source_recall"],
                        "citation rate": q["citation_rate"],
                        "answerable": q.get("answerable", True),
                        "faithfulness": q.get("faithfulness"),
                        "abstention rate": q.get("abstention_rate"),
                        "answer consistency": q["answer_consistency"],
                        "source consistency": q["source_consistency"],
                        "mean latency (s)": q["latency_mean_s"],
                    }
                    for q in rep["questions"]
                ]
            ).round(3),
            hide_index=True,
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------

with tab_review:
    st.markdown(intro_html(
        "Rate saved answers by hand. These ratings are how the automated judges get checked against a person."
    ), unsafe_allow_html=True)
    agent_runs = results.list_runs("agent")
    if not agent_runs:
        st.info("Human review rates answers from agent eval runs. Run "
                "`uv run python -m src.evals.run agent` first.")
    else:
        review_run = st.selectbox("Eval run", agent_runs, format_func=_run_label, key="review_run")
        questions = review_run.report["questions"]
        q_idx = st.selectbox("Question", range(len(questions)),
                             format_func=lambda i: questions[i]["question"][:120], key="review_q")
        q = questions[q_idx]
        run_idx = st.radio("Run", range(len(q["runs"])), horizontal=True,
                           format_func=lambda i: f"#{i + 1}", key="review_r")
        agent_run = q["runs"][run_idx]
        if agent_run.get("error"):
            st.error(agent_run["error"])
        else:
            st.markdown(agent_run["answer"])
            show_sources(store, agent_run["sources"])

        with st.form("review_form", clear_on_submit=True):
            rating = st.slider("Rating (1 = wrong or unsupported, 5 = accurate and well cited)", 1, 5, 3)
            notes = st.text_area("Notes")
            reviewer = st.text_input("Reviewer")
            if st.form_submit_button("Save review"):
                results.add_review(
                    HumanReview(
                        run_file=review_run.path.name,
                        question=q["question"],
                        run_index=int(run_idx),
                        rating=rating,
                        notes=notes,
                        reviewer=reviewer,
                    )
                )
                st.success("Saved.")

        reviews = [r for r in results.load_reviews() if r.run_file == review_run.path.name]
        if reviews:
            st.metric("Mean rating for this run", f"{sum(r.rating for r in reviews) / len(reviews):.2f}",
                      help=f"{len(reviews)} reviews")
            st.dataframe(pd.DataFrame([r.model_dump() for r in reviews]), hide_index=True,
                         width="stretch")

st.markdown(footer_html(), unsafe_allow_html=True)
