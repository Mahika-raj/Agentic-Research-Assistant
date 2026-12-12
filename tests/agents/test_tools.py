from __future__ import annotations

import threading
import time

from src.agents.tools import TOOL_DEFINITIONS, PaperStore, ResearchTools
from tests.agents.conftest import fake_search


def test_definitions_cover_all_handlers(tools: ResearchTools) -> None:
    names = {d["name"] for d in tools.definitions}
    assert names == {"search_papers", "get_paper_metadata", "get_paper_section"}
    for d in TOOL_DEFINITIONS:
        assert d["input_schema"]["type"] == "object"
        assert d["input_schema"]["required"]


def test_search_papers_formats_results_and_sources(tools: ResearchTools) -> None:
    result = tools.execute("search_papers", {"query": "fine-tuning defenses", "k": 2})
    assert not result.is_error
    assert "arxiv_id=2605.00001" in result.content
    assert "Adaptive Attacks on Fine-tuning Defenses" in result.content
    # Title missing from the chunk payload falls back to the metadata store.
    assert "Reference-Conditioned Video Decoders" in result.content
    assert result.arxiv_ids == ["2605.00001", "2605.00002"]


def test_search_papers_clamps_k(paper_store: PaperStore) -> None:
    seen: dict[str, int] = {}

    def spy(query: str, k: int = 5, alpha: float = 0.5):
        seen["k"] = k
        return fake_search(query, k, alpha)

    tools = ResearchTools(search_fn=spy, store=paper_store)
    tools.execute("search_papers", {"query": "x", "k": 99})
    assert seen["k"] == 10
    tools.execute("search_papers", {"query": "x", "k": 0})
    assert seen["k"] == 1


def test_search_papers_rejects_empty_query(tools: ResearchTools) -> None:
    result = tools.execute("search_papers", {"query": "   "})
    assert result.is_error


def test_search_papers_no_results(paper_store: PaperStore) -> None:
    tools = ResearchTools(search_fn=lambda q, k=5, alpha=0.5: [], store=paper_store)
    result = tools.execute("search_papers", {"query": "nothing"})
    assert not result.is_error
    assert result.content == "No results found."
    assert result.arxiv_ids == []


def test_searches_are_serialized(paper_store: PaperStore) -> None:
    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_search(query: str, k: int = 5, alpha: float = 0.5):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return []

    tools = ResearchTools(search_fn=slow_search, store=paper_store)
    threads = [threading.Thread(target=tools.execute, args=("search_papers", {"query": "q"})) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_active == 1


def test_get_paper_metadata(tools: ResearchTools) -> None:
    result = tools.execute("get_paper_metadata", {"arxiv_id": "2605.00001"})
    assert not result.is_error
    assert "title: Adaptive Attacks on Fine-tuning Defenses" in result.content
    assert "authors: A. Author, B. Author" in result.content
    assert "sections: Abstract, Introduction, Experimental Results" in result.content
    assert result.arxiv_ids == ["2605.00001"]


def test_get_paper_metadata_unknown_id(tools: ResearchTools) -> None:
    result = tools.execute("get_paper_metadata", {"arxiv_id": "9999.99999"})
    assert result.is_error


def test_get_paper_section_exact_and_partial(tools: ResearchTools) -> None:
    exact = tools.execute("get_paper_section", {"arxiv_id": "2605.00001", "section": "introduction"})
    assert "Open-weight models" in exact.content

    partial = tools.execute("get_paper_section", {"arxiv_id": "2605.00001", "section": "results"})
    assert not partial.is_error
    assert "All 15 defenses are broken." in partial.content


def test_get_paper_section_missing_lists_available(tools: ResearchTools) -> None:
    result = tools.execute("get_paper_section", {"arxiv_id": "2605.00001", "section": "Appendix"})
    assert result.is_error
    assert "Available: Abstract, Introduction, Experimental Results" in result.content


def test_get_paper_section_truncates(paper_store: PaperStore) -> None:
    tools = ResearchTools(search_fn=fake_search, store=paper_store, max_section_chars=20)
    result = tools.execute("get_paper_section", {"arxiv_id": "2605.00001", "section": "Abstract"})
    assert result.content.endswith("[truncated]")


def test_unknown_tool_and_bad_input(tools: ResearchTools) -> None:
    assert tools.execute("delete_everything", {}).is_error
    bad = tools.execute("get_paper_section", {"arxiv_id": "2605.00001"})  # missing "section"
    assert bad.is_error
    assert "Invalid input" in bad.content
