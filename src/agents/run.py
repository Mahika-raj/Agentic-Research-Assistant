"""CLI: ask the research assistant a question.

    uv run python -m src.agents.run "How do recent papers defend against malicious fine-tuning?"
    uv run python -m src.agents.run --mode multi "Compare approaches to video generation"
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from src.agents.factory import AgentConfig, build_multi_agent, build_single_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the agentic research assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["single", "multi"], default="single")
    parser.add_argument("--model", default=AgentConfig.model)
    parser.add_argument("--max-iterations", type=int, default=AgentConfig.max_iterations)
    parser.add_argument("--alpha", type=float, default=AgentConfig.alpha)
    parser.add_argument("--verbose", "-v", action="store_true", help="Print tool calls.")
    args = parser.parse_args()

    load_dotenv()
    config = AgentConfig(model=args.model, max_iterations=args.max_iterations, alpha=args.alpha)

    if args.mode == "single":
        result = build_single_agent(config).run(args.question)
        if args.verbose:
            for step in result.steps:
                for call in step.tool_calls:
                    print(f"  → {call.name}({call.input}){' [error]' if call.is_error else ''}")
        print(result.answer)
        print(
            f"\n— sources: {', '.join(result.sources) or 'none'} | tool calls: {result.tool_call_count}"
            f" | tokens in/out: {result.input_tokens}/{result.output_tokens} | {result.latency_s:.1f}s"
        )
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
        )


if __name__ == "__main__":
    main()
