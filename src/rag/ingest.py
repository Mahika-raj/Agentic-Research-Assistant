"""Ingest papers from arXiv into data/raw/."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import arxiv

RAW_DIR = Path("data/raw")
METADATA_FILE = RAW_DIR / "metadata.jsonl"


def _load_existing_ids() -> set[str]:
    if not METADATA_FILE.exists():
        return set()
    ids: set[str] = set()
    with METADATA_FILE.open() as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["arxiv_id"])
    return ids


def _arxiv_id(result: arxiv.Result) -> str:
    # entry_id looks like "http://arxiv.org/abs/2305.12345v1"
    return result.get_short_id().split("v")[0]


def ingest(limit: int, category: str) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    existing_ids = _load_existing_ids()
    print(f"Found {len(existing_ids)} already-downloaded papers.")

    client = arxiv.Client()
    search = arxiv.Search(
        query=f"cat:{category}",
        max_results=limit,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    downloaded = 0
    skipped = 0

    with METADATA_FILE.open("a") as meta_f:
        for result in client.results(search):
            paper_id = _arxiv_id(result)
            pdf_path = RAW_DIR / f"{paper_id}.pdf"

            if paper_id in existing_ids or pdf_path.exists():
                skipped += 1
                continue

            print(f"[{downloaded + skipped + 1}/{limit}] Downloading {paper_id}: {result.title[:70]}")

            # Download PDF
            pdf_url = result.pdf_url
            try:
                urllib.request.urlretrieve(pdf_url, pdf_path)
            except Exception as exc:
                print(f"  WARNING: failed to download PDF for {paper_id}: {exc}")
                continue

            # Append metadata
            record = {
                "arxiv_id": paper_id,
                "title": result.title,
                "authors": [a.name for a in result.authors],
                "abstract": result.summary,
                "published": result.published.isoformat() if result.published else None,
                "categories": result.categories,
            }
            meta_f.write(json.dumps(record) + "\n")
            meta_f.flush()

            existing_ids.add(paper_id)
            downloaded += 1

    print(f"\nDone. Downloaded: {downloaded}, Skipped (already present): {skipped}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest arXiv papers into data/raw/")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--category", type=str, default="cs.LG")
    args = parser.parse_args()
    ingest(limit=args.limit, category=args.category)


if __name__ == "__main__":
    main()
