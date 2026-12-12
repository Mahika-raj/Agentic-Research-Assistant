from __future__ import annotations

import json
from pathlib import Path

from src.agents.agent import FINAL_ANSWER_NUDGE, ResearchAgent
from src.agents.tools import ResearchTools
from src.agents.tracing import TraceWriter, read_jsonl
from tests.agents.conftest import ScriptedLLM, message, text_block, tool_block


def test_answers_directly_without_tools(tools: ResearchTools) -> None:
    llm = ScriptedLLM([message([text_block("Not in the corpus.")], "end_turn")])
    result = ResearchAgent(llm, tools).run("What is the capital of France?")  # type: ignore[arg-type]

    assert result.answer == "Not in the corpus."
    assert result.stop_reason == "end_turn"
    assert result.tool_call_count == 0
    assert result.sources == []
    assert len(llm.calls) == 1
    assert llm.calls[0]["tools"] == tools.definitions
    assert llm.calls[0]["tool_choice"] is None


def test_tool_loop_executes_tools_and_returns_results(tools: ResearchTools) -> None:
    llm = ScriptedLLM(
        [
            message(
                [
                    text_block("Let me search."),
                    tool_block("search_papers", {"query": "fine-tuning defenses"}, "tu_1"),
                    tool_block("get_paper_metadata", {"arxiv_id": "2605.00001"}, "tu_2"),
                ],
                "tool_use",
            ),
            message([text_block("Defenses fail under adaptive attacks [2605.00001].")], "end_turn"),
        ]
    )
    result = ResearchAgent(llm, tools).run("Do fine-tuning defenses work?")  # type: ignore[arg-type]

    assert result.answer == "Defenses fail under adaptive attacks [2605.00001]."
    assert result.tool_call_count == 2
    assert result.sources == ["2605.00001", "2605.00002"]
    assert result.input_tokens == 200 and result.output_tokens == 40

    # Both tool results go back in a single user message, matched by tool_use_id.
    second_call_messages = llm.calls[1]["messages"]
    tool_results_msg = second_call_messages[-1]
    assert tool_results_msg["role"] == "user"
    ids = [b["tool_use_id"] for b in tool_results_msg["content"]]
    assert ids == ["tu_1", "tu_2"]
    assert all(b["type"] == "tool_result" for b in tool_results_msg["content"])


def test_tool_errors_are_reported_to_model(tools: ResearchTools) -> None:
    llm = ScriptedLLM(
        [
            message([tool_block("get_paper_section", {"arxiv_id": "2605.00001", "section": "Appendix"}, "tu_1")], "tool_use"),
            message([text_block("No appendix.")], "end_turn"),
        ]
    )
    result = ResearchAgent(llm, tools).run("Read the appendix")  # type: ignore[arg-type]

    tool_result = llm.calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert result.steps[0].tool_calls[0].is_error


def test_max_iterations_forces_final_answer(tools: ResearchTools) -> None:
    search_turn = lambda i: message([tool_block("search_papers", {"query": f"q{i}"}, f"tu_{i}")], "tool_use")  # noqa: E731
    llm = ScriptedLLM([search_turn(1), search_turn(2), message([text_block("Best effort answer.")], "end_turn")])
    result = ResearchAgent(llm, tools, max_iterations=2).run("Hard question")  # type: ignore[arg-type]

    assert result.answer == "Best effort answer."
    assert result.stop_reason == "max_iterations"
    final_call = llm.calls[-1]
    assert final_call["tool_choice"] == {"type": "none"}
    last_user_content = final_call["messages"][-1]["content"]
    assert last_user_content[-1] == {"type": "text", "text": FINAL_ANSWER_NUDGE}


def test_non_tool_stop_reasons_are_surfaced(tools: ResearchTools) -> None:
    llm = ScriptedLLM([message([text_block("partial")], "max_tokens")])
    result = ResearchAgent(llm, tools).run("q")  # type: ignore[arg-type]
    assert result.stop_reason == "max_tokens"
    assert result.answer == "partial"


def test_run_is_traced(tools: ResearchTools, tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            message([tool_block("search_papers", {"query": "q"}, "tu_1")], "tool_use"),
            message([text_block("Answer.")], "end_turn"),
        ]
    )
    tracer = TraceWriter(tmp_path)
    result = ResearchAgent(llm, tools, tracer=tracer).run("q")  # type: ignore[arg-type]

    rows = read_jsonl(tmp_path / "agent_runs.jsonl")
    assert len(rows) == 1
    assert rows[0]["kind"] == "single"
    assert rows[0]["run_id"] == result.run_id
    assert rows[0]["result"]["steps"][0]["tool_calls"][0]["name"] == "search_papers"
    json.dumps(rows[0])  # round-trips


def test_trace_false_skips_writing(tools: ResearchTools, tmp_path: Path) -> None:
    llm = ScriptedLLM([message([text_block("A")], "end_turn")])
    ResearchAgent(llm, tools, tracer=TraceWriter(tmp_path)).run("q", trace=False)  # type: ignore[arg-type]
    assert read_jsonl(tmp_path / "agent_runs.jsonl") == []
