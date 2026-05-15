"""Chunk parsed paper JSONs into fixed or semantic chunks."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import tiktoken

PARSED_DIR = Path("data/parsed")
_ENCODING = tiktoken.get_encoding("cl100k_base")


@dataclass
class ChunkConfig:
    strategy: Literal["fixed", "semantic"] = "semantic"
    chunk_size: int = 512  # tokens
    overlap: int = 50  # tokens


@dataclass
class Chunk:
    id: str
    arxiv_id: str
    text: str
    position: int
    section: Optional[str] = None
    metadata: dict = field(default_factory=dict)


def _token_len(text: str) -> int:
    return len(_ENCODING.encode(text, disallowed_special=()))


def _fixed_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into token-bounded chunks with overlap."""
    tokens = _ENCODING.encode(text, disallowed_special=())
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        chunks.append(_ENCODING.decode(window))
        if start + chunk_size >= len(tokens):
            break
    return chunks


def _semantic_split(parsed_json: dict, config: ChunkConfig) -> list[tuple[str, Optional[str]]]:
    """Return (text, section_heading) pairs split by section, then paragraph, then fixed."""
    results: list[tuple[str, Optional[str]]] = []

    for section in parsed_json.get("sections", []):
        heading: Optional[str] = section.get("heading") or None
        text: str = section.get("text", "").strip()
        if not text:
            continue

        if _token_len(text) <= config.chunk_size:
            results.append((text, heading))
            continue

        # Sub-split by paragraphs
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        current_parts: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = _token_len(para)

            if para_tokens > config.chunk_size:
                # Flush current buffer first
                if current_parts:
                    results.append(("\n\n".join(current_parts), heading))
                    current_parts = []
                    current_tokens = 0
                # Fall back to fixed split for oversized paragraph
                for sub in _fixed_split(para, config.chunk_size, config.overlap):
                    results.append((sub, heading))
                continue

            if current_tokens + para_tokens > config.chunk_size and current_parts:
                results.append(("\n\n".join(current_parts), heading))
                current_parts = []
                current_tokens = 0

            current_parts.append(para)
            current_tokens += para_tokens

        if current_parts:
            results.append(("\n\n".join(current_parts), heading))

    return results


def chunk_paper(parsed_json: dict, config: ChunkConfig) -> list[Chunk]:
    arxiv_id: str = parsed_json.get("arxiv_id", "unknown")

    if config.strategy == "fixed":
        full_text: str = parsed_json.get("full_text", "")
        texts = [(t, None) for t in _fixed_split(full_text, config.chunk_size, config.overlap)]
    else:
        texts = _semantic_split(parsed_json, config)

    chunks: list[Chunk] = []
    for position, (text, section) in enumerate(texts):
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                id=f"{arxiv_id}_chunk_{position}",
                arxiv_id=arxiv_id,
                text=text,
                position=position,
                section=section,
                metadata={
                    "title": parsed_json.get("title", ""),
                    "strategy": config.strategy,
                },
            )
        )

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Spot-check chunking output.")
    parser.add_argument("--strategy", choices=["fixed", "semantic"], default="semantic")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--limit", type=int, default=5, help="Max chunks to print.")
    parser.add_argument("--paper", type=str, default=None, help="Specific arxiv_id to chunk.")
    args = parser.parse_args()

    config = ChunkConfig(
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    if args.paper:
        paths = [PARSED_DIR / f"{args.paper}.json"]
    else:
        paths = sorted(PARSED_DIR.glob("*.json"))[:1]

    for path in paths:
        with path.open() as f:
            doc = json.load(f)

        chunks = chunk_paper(doc, config)
        print(f"\n=== {doc.get('arxiv_id')} — {len(chunks)} chunks ===")
        for chunk in chunks[: args.limit]:
            print(f"\n[{chunk.id}] section={chunk.section!r} tokens≈{_token_len(chunk.text)}")
            print(chunk.text[:300])


if __name__ == "__main__":
    main()
