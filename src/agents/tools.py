"""Tools the research agents can call: corpus search, paper metadata, and section reads."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.rag.search import SearchResult

SearchFn = Callable[..., list[SearchResult]]


# ---------------------------------------------------------------------------
# Paper store — metadata.jsonl + parsed section JSONs
# ---------------------------------------------------------------------------

@dataclass
class PaperMetadata:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    published: str
    categories: list[str]


class PaperStore:
    """Read-only access to paper metadata and parsed sections on disk."""

    def __init__(
        self,
        metadata_path: Path | str = Path("data/raw/metadata.jsonl"),
        parsed_dir: Path | str = Path("data/parsed"),
    ) -> None:
        self._metadata_path = Path(metadata_path)
        self._parsed_dir = Path(parsed_dir)
        self._metadata: dict[str, PaperMetadata] | None = None

    def _load_metadata(self) -> dict[str, PaperMetadata]:
        if self._metadata is None:
            records: dict[str, PaperMetadata] = {}
            if self._metadata_path.exists():
                with self._metadata_path.open() as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        records[row["arxiv_id"]] = PaperMetadata(
                            arxiv_id=row["arxiv_id"],
                            title=row.get("title", ""),
                            authors=list(row.get("authors", [])),
                            abstract=row.get("abstract", ""),
                            published=row.get("published", ""),
                            categories=list(row.get("categories", [])),
                        )
            self._metadata = records
        return self._metadata

    def all_metadata(self) -> list[PaperMetadata]:
        return list(self._load_metadata().values())

    def get_metadata(self, arxiv_id: str) -> PaperMetadata | None:
        return self._load_metadata().get(arxiv_id)

    def get_sections(self, arxiv_id: str) -> list[dict[str, str]] | None:
        path = self._parsed_dir / f"{arxiv_id}.json"
        if not path.exists():
            return None
        with path.open() as f:
            doc = json.load(f)
        return [
            {"heading": s.get("heading") or "", "text": s.get("text", "")}
            for s in doc.get("sections", [])
        ]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    arxiv_ids: list[str] = field(default_factory=list)  # papers this result drew on


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_papers",
        "description": (
            "Hybrid (dense + BM25) search over chunks of ~100 recent arXiv machine-learning "
            "papers. Returns the best-matching text chunks with their arxiv_id, paper title, "
            "section and relevance score. Use specific technical phrasing; run several "
            "searches with different wording when the first results are weak."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "k": {
                    "type": "integer",
                    "description": "Number of chunks to return (1-10, default 5).",
                    "minimum": 1,
                    "maximum": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_paper_metadata",
        "description": (
            "Get a paper's title, authors, publication date, categories, abstract and the "
            "list of section headings available for get_paper_section."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arxiv_id": {"type": "string", "description": "arXiv id, e.g. 2605.14605."},
            },
            "required": ["arxiv_id"],
        },
    },
    {
        "name": "get_paper_section",
        "description": (
            "Read the full text of one section of a paper (e.g. 'Introduction', 'Methods', "
            "'Results', 'Conclusion'). Matching is case-insensitive and accepts partial "
            "headings. Long sections are truncated."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arxiv_id": {"type": "string", "description": "arXiv id, e.g. 2605.14605."},
                "section": {"type": "string", "description": "Section heading to read."},
            },
            "required": ["arxiv_id", "section"],
        },
    },
]


class ResearchTools:
    """Executes agent tool calls against the RAG search function and the paper store.

    Searches are serialized with a lock: the local on-disk Qdrant store allows only
    one open client at a time, and researchers in the multi-agent pipeline run in
    parallel threads.
    """

    def __init__(
        self,
        search_fn: SearchFn,
        store: PaperStore,
        default_k: int = 5,
        alpha: float = 0.5,
        snippet_chars: int = 700,
        max_section_chars: int = 8000,
    ) -> None:
        self._search_fn = search_fn
        self._store = store
        self._default_k = default_k
        self._alpha = alpha
        self._snippet_chars = snippet_chars
        self._max_section_chars = max_section_chars
        self._search_lock = threading.Lock()

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    def execute(self, name: str, tool_input: dict[str, Any]) -> ToolResult:
        handlers: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "search_papers": self._search_papers,
            "get_paper_metadata": self._get_paper_metadata,
            "get_paper_section": self._get_paper_section,
        }
        handler = handlers.get(name)
        if handler is None:
            return ToolResult(content=f"Unknown tool: {name}", is_error=True)
        try:
            return handler(tool_input)
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(content=f"Invalid input for {name}: {exc}", is_error=True)

    # -- handlers ----------------------------------------------------------- #

    def _search_papers(self, tool_input: dict[str, Any]) -> ToolResult:
        query = str(tool_input["query"]).strip()
        if not query:
            return ToolResult(content="query must not be empty", is_error=True)
        k = int(tool_input.get("k", self._default_k))
        k = max(1, min(k, 10))

        with self._search_lock:
            results = self._search_fn(query, k=k, alpha=self._alpha)

        if not results:
            return ToolResult(content="No results found.")

        lines: list[str] = []
        for rank, r in enumerate(results, start=1):
            title = r.metadata.get("title") or self._title_for(r.arxiv_id)
            snippet = " ".join(r.text.split())[: self._snippet_chars]
            lines.append(
                f"[{rank}] arxiv_id={r.arxiv_id} | title={title} | "
                f"section={r.section or 'unknown'} | score={r.score:.3f}\n{snippet}"
            )
        ids = list(dict.fromkeys(r.arxiv_id for r in results))
        return ToolResult(content="\n\n".join(lines), arxiv_ids=ids)

    def _get_paper_metadata(self, tool_input: dict[str, Any]) -> ToolResult:
        arxiv_id = str(tool_input["arxiv_id"]).strip()
        meta = self._store.get_metadata(arxiv_id)
        sections = self._store.get_sections(arxiv_id)
        if meta is None and sections is None:
            return ToolResult(content=f"No paper with arxiv_id {arxiv_id} in the corpus.", is_error=True)

        parts: list[str] = [f"arxiv_id: {arxiv_id}"]
        if meta is not None:
            parts += [
                f"title: {meta.title}",
                f"authors: {', '.join(meta.authors)}",
                f"published: {meta.published}",
                f"categories: {', '.join(meta.categories)}",
                f"abstract: {meta.abstract}",
            ]
        if sections is not None:
            headings = [s["heading"] for s in sections if s["heading"]]
            parts.append(f"sections: {', '.join(headings)}")
        return ToolResult(content="\n".join(parts), arxiv_ids=[arxiv_id])

    def _get_paper_section(self, tool_input: dict[str, Any]) -> ToolResult:
        arxiv_id = str(tool_input["arxiv_id"]).strip()
        wanted = str(tool_input["section"]).strip().lower()
        sections = self._store.get_sections(arxiv_id)
        if sections is None:
            return ToolResult(content=f"No parsed text for arxiv_id {arxiv_id}.", is_error=True)

        exact = [s for s in sections if s["heading"].lower() == wanted]
        partial = [s for s in sections if wanted and wanted in s["heading"].lower()]
        matches = exact or partial
        if not matches:
            headings = ", ".join(s["heading"] for s in sections if s["heading"])
            return ToolResult(
                content=f"Section '{tool_input['section']}' not found. Available: {headings}",
                is_error=True,
            )

        text = "\n\n".join(f"## {s['heading']}\n{s['text']}" for s in matches)
        if len(text) > self._max_section_chars:
            text = text[: self._max_section_chars] + "\n...[truncated]"
        return ToolResult(content=text, arxiv_ids=[arxiv_id])

    def _title_for(self, arxiv_id: str) -> str:
        meta = self._store.get_metadata(arxiv_id)
        return meta.title if meta else "unknown"
