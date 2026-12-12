"""CLI: ask the research assistant a question.

    uv run python -m src.agents.run "How do recent papers defend against malicious fine-tuning?"
    uv run python -m src.agents.run --verify "How do recent papers defend against malicious fine-tuning?"
    uv run python -m src.agents.run --mode multi --verify "Compare approaches to video generation"
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from src.agents.factory import AgentConfig, build_multi_agent, build_single_agent, build_verifier
from src.agents.tracing import TraceWriter
from src.agents.verifier import VerificationResult

_MARK = {"supported": "✓", "partially_supported": "~", "unsupported": "✗", "no_citation": "?"}


def print_verification(v: VerificationResult, verbose: bool) -> None:
    print(
        f"\n— verifier: {v.n_claims} claims · {v.count('supported')} supported · "
        f"{v.count('partially_supported')} partial · {v.count('unsupported')} unsupported · "
        f"{v.count('no_citation')} uncited · faithfulness {v.faithfulness:.2f} · "
        f"{'answer revised' if v.revised else 'no changes needed'} · {v.latency_s:.1f}s"
    )
    if verbose:
        for c in v.verdicts:
            if c.verdict != "supported":
                print(f"  {_MARK[c.verdict]} {c.claim}  ({c.reason})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the agentic research assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["single", "multi"], default="single")
    parser.add_argument("--verify", action="store_true", help="Fact-check the answer against cited papers.")
    parser.add_argument("--model", default=AgentConfig.model, help="Writer model (the agents).")
    parser.add_argument("--verifier-model", default=AgentConfig.verifier_model, help="Checker model (the verifier).")
    parser.add_argument("--temperature", type=float, default=AgentConfig.temperature)
    parser.add_argument("--max-iterations", type=int, default=AgentConfig.max_iterations)
    parser.add_argument("--alpha", type=float, default=AgentConfig.alpha)
    parser.add_argument("--verbose", "-v", action="store_true", help="Print tool calls and flagged claims.")
    args = parser.parse_args()

    load_dotenv()
    config = AgentConfig(
        model=args.model,
        verifier_model=args.verifier_model,
        temperature=args.temperature,
        max_iterations=args.max_iterations,
        alpha=args.alpha,
        verify=args.verify,
    )

    if args.mode == "single":
        result = build_single_agent(config).run(args.question)
        if args.verbose:
            for step in result.steps:
                for call in step.tool_calls:
                    print(f"  → {call.name}({call.input}){' [error]' if call.is_error else ''}")
        verification = build_verifier(config).verify(args.question, result.answer) if args.verify else None
        if verification is not None:
            TraceWriter(config.traces_dir).write("verification", result.run_id, verification)
        print(verification.revised_answer if verification else result.answer)
        print(
            f"\n— sources: {', '.join(result.sources) or 'none'} | tool calls: {result.tool_call_count}"
            f" | tokens in/out: {result.input_tokens}/{result.output_tokens} | {result.latency_s:.1f}s"
        )
        if verification is not None:
            print_verification(verification, args.verbose)
    else:
        multi = build_multi_agent(config).run(args.question)
        if args.verbose:
            for i, sub in enumerate(multi.plan.sub_questions, start=1):
                print(f"  [{i}] {sub.question}")
        print(multi.answer)
        t = multi.timings
        print(
            f"\n— sources: {', '.join(multi.sources) or 'none'} | plan {t.plan_s:.1f}s, research "
            f"{t.research_s:.1f}s, analysis {t.analysis_s:.1f}s, writing {t.writing_s:.1f}s"
            + (f", verify {t.verify_s:.1f}s" if multi.verification else "")
        )
        if multi.verification is not None:
            print_verification(multi.verification, args.verbose)


if __name__ == "__main__":
    main()
