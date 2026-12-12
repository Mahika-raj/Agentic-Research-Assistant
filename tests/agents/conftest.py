from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.agents.tools import PaperStore, ResearchTools
from src.rag.search import SearchResult

PAPERS: list[dict[str, Any]] = [
    {
        "arxiv_id": "2605.00001",
        "title": "Adaptive Attacks on Fine-tuning Defenses",
        "authors": ["A. Author", "B. Author"],
        "abstract": "We study defenses. They all fail under adaptive attacks that account for the defense. We propose a unified attack.",
        "published": "2026-05-14T00:00:00+00:00",
        "categories": ["cs.LG"],
    },
    {
        "arxiv_id": "2605.00002",
        "title": "Reference-Conditioned Video Decoders",
        "authors": ["C. Author"],
        "abstract": "Video decoders lose detail. We condition the decoder on a reference frame. PSNR improves.",
        "published": "2026-05-14T00:00:00+00:00",
        "categories": ["cs.CV", "cs.LG"],
    },
]

SECTIONS: dict[str, list[dict[str, str]]] = {
    "2605.00001": [
        {"heading": "Abstract", "text": "We study defenses against malicious fine-tuning."},
        {"heading": "Introduction", "text": "Open-weight models can be fine-tuned."},
        {"heading": "Experimental Results", "text": "All 15 defenses are broken."},
    ],
    "2605.00002": [
        {"heading": "Abstract", "text": "Reference attention in the VAE decoder."},
    ],
}


@pytest.fixture
def paper_store(tmp_path: Path) -> PaperStore:
    raw = tmp_path / "raw"
    parsed = tmp_path / "parsed"
    raw.mkdir()
    parsed.mkdir()
    with (raw / "metadata.jsonl").open("w") as f:
        for p in PAPERS:
            f.write(json.dumps(p) + "\n")
    for aid, sections in SECTIONS.items():
        (parsed / f"{aid}.json").write_text(json.dumps({"arxiv_id": aid, "sections": sections}))
    return PaperStore(metadata_path=raw / "metadata.jsonl", parsed_dir=parsed)


def fake_search(query: str, k: int = 5, alpha: float = 0.5) -> list[SearchResult]:
    hits = [
        SearchResult(
            chunk_id="2605.00001_0",
            arxiv_id="2605.00001",
            text="Defenses fail under adaptive adversaries.",
            section="Abstract",
            score=0.9,
            dense_score=0.7,
            sparse_score=5.0,
            metadata={"title": PAPERS[0]["title"]},
        ),
        SearchResult(
            chunk_id="2605.00002_0",
            arxiv_id="2605.00002",
            text="Reference attention improves detail.",
            section="Abstract",
            score=0.4,
            dense_score=0.3,
            sparse_score=1.0,
            metadata={},
        ),
    ]
    return hits[:k]


@pytest.fixture
def tools(paper_store: PaperStore) -> ResearchTools:
    return ResearchTools(search_fn=fake_search, store=paper_store)


# ---------------------------------------------------------------------------
# Fake Anthropic responses
# ---------------------------------------------------------------------------

def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_block(name: str, tool_input: dict[str, Any], block_id: str) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def message(content: list[SimpleNamespace], stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        model="claude-sonnet-4-6",
    )


class ScriptedLLM:
    """Stands in for LLMClient: returns scripted messages and records every call."""

    def __init__(self, responses: list[SimpleNamespace] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def create_message(self, messages, system=None, tools=None, tool_choice=None):  # noqa: ANN001
        # Snapshot the message list: the agent mutates it after the call.
        self.calls.append(
            {"messages": [dict(m) for m in messages], "system": system, "tools": tools, "tool_choice": tool_choice}
        )
        return self._responses.pop(0)
