"""Eval CLI. Results are written to evals/results/ (git-ignored).

    uv run python -m src.evals.run                      # retrieval alpha sweep (no API key needed)
    uv run python -m src.evals.run retrieval --alpha 0.5 --k 10
    uv run python -m src.evals.run agent --mode single --n-questions 5 --runs 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.agents.factory import AgentConfig, build_multi_agent, build_single_agent
from src.agents.tools import PaperStore, SearchFn
from src.evals.agent_eval import AgentRun, EmbedFn, from_multi, from_single, run_agent_eval
from src.evals.datasets import (
    build_agent_question_set,
    build_known_item_set,
    load_agent_jsonl,
    load_retrieval_jsonl,
)
from src.evals.retrieval_eval import RetrievalEvalReport, run_alpha_sweep, run_retrieval_eval
from src.evals.storage import ResultsStore


def _search_fn() -> SearchFn:
    from src.rag.search import search

    return search


def _embed_fn() -> EmbedFn:
    from fastembed import TextEmbedding

    from src.rag.index import EMBEDDING_MODEL

    model = TextEmbedding(EMBEDDING_MODEL)
    return lambda texts: [v.tolist() for v in model.embed(texts)]


def _print_retrieval(reports: list[RetrievalEvalReport]) -> None:
    header = f"{'alpha':>5} {'kind':<18} {'n':>4} {'P@k':>6} {'R@k':>6} {'Hit@k':>6} {'MRR':>6} {'p50 ms':>7} {'p95 ms':>7}"
    print(header)
    print("-" * len(header))
    for rep in reports:
        for kind, s in [("overall", rep.overall), *rep.by_kind.items()]:
            print(
                f"{rep.alpha:>5.2f} {kind:<18} {s.n:>4} {s.precision_at_k:>6.3f} {s.recall_at_k:>6.3f} "
                f"{s.hit_at_k:>6.3f} {s.mrr:>6.3f} {s.latency_p50_s * 1000:>7.1f} {s.latency_p95_s * 1000:>7.1f}"
            )


def cmd_retrieval(args: argparse.Namespace, store: ResultsStore) -> None:
    papers = PaperStore(metadata_path=args.metadata, parsed_dir=args.parsed_dir)
    examples = (
        load_retrieval_jsonl(args.dataset)
        if args.dataset
        else build_known_item_set(papers, n=args.n_papers, seed=args.seed)
    )
    meta = {"k": args.k, "n_examples": len(examples), "dataset": str(args.dataset or "known-item"), "seed": args.seed}

    if args.alpha is None:
        reports = run_alpha_sweep(examples, _search_fn(), alphas=args.alphas, k=args.k)
        path = store.save("retrieval_sweep", reports, meta)
    else:
        reports = [run_retrieval_eval(examples, _search_fn(), k=args.k, alpha=args.alpha)]
        path = store.save("retrieval", reports[0], meta)

    _print_retrieval(reports)
    print(f"\nSaved {path}")


def cmd_agent(args: argparse.Namespace, store: ResultsStore) -> None:
    load_dotenv()
    papers = PaperStore(metadata_path=args.metadata, parsed_dir=args.parsed_dir)
    examples = (
        load_agent_jsonl(args.dataset)
        if args.dataset
        else build_agent_question_set(papers, n=args.n_questions, seed=args.seed)
    )
    config = AgentConfig(
        model=args.model, metadata_path=args.metadata, parsed_dir=args.parsed_dir
    )

    if args.mode == "single":
        agent = build_single_agent(config)
        runner = lambda q: from_single(agent.run(q))  # noqa: E731
    else:
        orchestrator = build_multi_agent(config)
        runner = lambda q: from_multi(orchestrator.run(q))  # noqa: E731

    def _runner(question: str) -> AgentRun:
        run = runner(question)
        print(f"  {run.latency_s:6.1f}s  sources={run.sources[:4]}  {question[:70]}")
        return run

    report = run_agent_eval(
        examples,
        _runner,
        runs_per_question=args.runs,
        embed_fn=None if args.no_consistency else _embed_fn(),
        mode=args.mode,
    )
    path = store.save(
        "agent",
        report,
        {"model": args.model, "mode": args.mode, "dataset": str(args.dataset or "known-item"), "seed": args.seed},
    )
    s = report.overall
    print(
        f"\nquestions={s.n_questions} runs={s.n_runs} errors={s.n_errors}\n"
        f"source recall={s.source_recall:.3f}  citation rate={s.citation_rate:.3f}\n"
        f"answer consistency={s.answer_consistency:.3f}  source consistency={s.source_consistency:.3f}\n"
        f"latency p50={s.latency_p50_s:.1f}s p95={s.latency_p95_s:.1f}s  "
        f"tokens in/out={s.mean_input_tokens:.0f}/{s.mean_output_tokens:.0f}  tool calls={s.mean_tool_calls:.1f}"
    )
    print(f"\nSaved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval or agent evals.")
    parser.add_argument("--results-dir", type=Path, default=Path("evals/results"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.jsonl"))
    parser.add_argument("--parsed-dir", type=Path, default=Path("data/parsed"))
    parser.add_argument("--seed", type=int, default=0)
    sub = parser.add_subparsers(dest="command")

    r = sub.add_parser("retrieval", help="Retrieval metrics (default; no API key needed).")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--alpha", type=float, default=None, help="Evaluate one alpha instead of a sweep.")
    r.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    r.add_argument("--n-papers", type=int, default=50)
    r.add_argument("--dataset", type=Path, default=None, help="Custom JSONL gold set.")

    a = sub.add_parser("agent", help="Agent quality, latency and consistency (calls the API).")
    a.add_argument("--mode", choices=["single", "multi"], default="single")
    a.add_argument("--model", default=AgentConfig.model)
    a.add_argument("--n-questions", type=int, default=5)
    a.add_argument("--runs", type=int, default=3, help="Runs per question, for consistency.")
    a.add_argument("--dataset", type=Path, default=None, help="Custom JSONL question set.")
    a.add_argument("--no-consistency", action="store_true", help="Skip answer embedding.")

    args = parser.parse_args()
    store = ResultsStore(args.results_dir)

    if args.command == "agent":
        cmd_agent(args, store)
    else:
        if args.command is None:
            args = parser.parse_args([*_global_argv(args), "retrieval"])
        cmd_retrieval(args, store)


def _global_argv(args: argparse.Namespace) -> list[str]:
    return [
        "--results-dir", str(args.results_dir),
        "--metadata", str(args.metadata),
        "--parsed-dir", str(args.parsed_dir),
        "--seed", str(args.seed),
    ]


if __name__ == "__main__":
    main()
