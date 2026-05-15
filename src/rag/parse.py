"""Parse PDFs from data/raw/ into structured JSON in data/parsed/."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pypdf import PdfReader

RAW_DIR = Path("data/raw")
PARSED_DIR = Path("data/parsed")
METADATA_FILE = RAW_DIR / "metadata.jsonl"

# Ordered list of common section headings (case-insensitive match at line start)
SECTION_HEADINGS = [
    "abstract",
    "introduction",
    "background",
    "related work",
    "preliminaries",
    "problem formulation",
    "problem statement",
    "method",
    "methods",
    "methodology",
    "approach",
    "model",
    "framework",
    "architecture",
    "experiments",
    "experiment",
    "experimental",
    "experimental setup",
    "results",
    "evaluation",
    "discussion",
    "analysis",
    "ablation",
    "conclusion",
    "conclusions",
    "limitations",
    "future work",
    "acknowledgements",
    "acknowledgments",
    "references",
    "appendix",
]

# Match a heading line: optional section number, then a known heading word/phrase
_HEADING_RE = re.compile(
    r"^(?:\d+\.?\s+)?(" + "|".join(re.escape(h) for h in SECTION_HEADINGS) + r")\s*$",
    re.IGNORECASE,
)

# Artifacts to strip: lone page numbers, "Preprint" notices, URLs that are clearly headers
_PAGE_NUM_RE = re.compile(r"^\d+$")
_PREPRINT_RE = re.compile(r"preprint\.?\s*(do not distribute|under review|arxiv)", re.IGNORECASE)
_HEADER_FOOTER_RE = re.compile(
    r"^(preprint|under review|accepted at|published at|arxiv:\d{4}\.\d+)", re.IGNORECASE
)


def _clean_text(raw: str) -> str:
    lines = raw.splitlines()
    cleaned: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            cleaned.append("")
            continue
        if _PAGE_NUM_RE.match(line):
            continue
        if _PREPRINT_RE.search(line):
            continue
        if _HEADER_FOOTER_RE.match(line):
            continue
        cleaned.append(line)

    # Collapse 3+ consecutive blank lines into 2
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned))
    # Collapse runs of spaces/tabs within a line
    result = re.sub(r"[ \t]{2,}", " ", result)
    return result.strip()


def _extract_sections(text: str) -> list[dict[str, str]]:
    lines = text.splitlines()
    sections: list[dict[str, str]] = []
    current_heading = "Preamble"
    current_lines: list[str] = []

    for line in lines:
        m = _HEADING_RE.match(line.strip())
        if m:
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append({"heading": current_heading, "text": body})
            current_heading = m.group(1).title()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append({"heading": current_heading, "text": body})

    return sections


def _load_metadata() -> dict[str, dict]:
    meta: dict[str, dict] = {}
    if not METADATA_FILE.exists():
        return meta
    with METADATA_FILE.open() as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                meta[record["arxiv_id"]] = record
    return meta


def parse_pdf(pdf_path: Path, title: str) -> dict:
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)

    raw_text = "\n".join(pages)
    full_text = _clean_text(raw_text)
    sections = _extract_sections(full_text)
    return {"full_text": full_text, "sections": sections}


def parse_all() -> None:
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    metadata = _load_metadata()

    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    total = len(pdfs)
    skipped = 0
    parsed = 0
    failed = 0

    for i, pdf_path in enumerate(pdfs, 1):
        arxiv_id = pdf_path.stem
        out_path = PARSED_DIR / f"{arxiv_id}.json"

        if out_path.exists():
            skipped += 1
            continue

        meta = metadata.get(arxiv_id, {})
        title = meta.get("title", "")
        print(f"[{i}/{total}] Parsing {arxiv_id}: {title[:70]}")

        try:
            result = parse_pdf(pdf_path, title)
        except Exception as exc:
            print(f"  WARNING: failed to parse {arxiv_id}: {exc}")
            failed += 1
            continue

        record = {
            "arxiv_id": arxiv_id,
            "title": title,
            "sections": result["sections"],
            "full_text": result["full_text"],
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        parsed += 1

    print(f"\nDone. Parsed: {parsed}, Skipped: {skipped}, Failed: {failed}")


def main() -> None:
    parse_all()


if __name__ == "__main__":
    main()
