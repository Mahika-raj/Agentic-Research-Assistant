"""Persist eval reports and human reviews under evals/results/ (git-ignored)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ReportKind = Literal["retrieval", "retrieval_sweep", "agent", "verifier_ablation"]
HUMAN_REVIEWS_FILE = "human_reviews.jsonl"


class SavedRun(BaseModel):
    path: Path
    kind: ReportKind
    created_at: str
    meta: dict[str, Any] = Field(default_factory=dict)
    report: Any  # a report dict, or a list of report dicts for a sweep


class HumanReview(BaseModel):
    run_file: str
    question: str
    run_index: int
    rating: int = Field(ge=1, le=5)
    notes: str = ""
    reviewer: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ResultsStore:
    def __init__(self, results_dir: Path | str = Path("evals/results")) -> None:
        self._dir = Path(results_dir)

    @property
    def directory(self) -> Path:
        return self._dir

    def save(
        self,
        kind: ReportKind,
        report: BaseModel | list[BaseModel],
        meta: dict[str, Any] | None = None,
    ) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        payload_report: Any = (
            [r.model_dump(mode="json") for r in report]
            if isinstance(report, list)
            else report.model_dump(mode="json")
        )
        payload = {
            "kind": kind,
            "created_at": now.isoformat(),
            "meta": meta or {},
            "report": payload_report,
        }
        path = self._dir / f"{now.strftime('%Y%m%dT%H%M%S_%f')}_{kind}.json"
        path.write_text(json.dumps(payload, indent=2))
        return path

    def list_runs(self, kind: ReportKind | None = None) -> list[SavedRun]:
        """Saved runs, newest first. Unreadable files are skipped."""
        if not self._dir.exists():
            return []
        runs: list[SavedRun] = []
        for path in sorted(self._dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text())
                run = SavedRun(path=path, **data)
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
            if kind is None or run.kind == kind:
                runs.append(run)
        return runs

    # -- human review ------------------------------------------------------- #

    def add_review(self, review: HumanReview) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        with (self._dir / HUMAN_REVIEWS_FILE).open("a") as f:
            f.write(review.model_dump_json() + "\n")

    def load_reviews(self) -> list[HumanReview]:
        path = self._dir / HUMAN_REVIEWS_FILE
        if not path.exists():
            return []
        reviews: list[HumanReview] = []
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    reviews.append(HumanReview.model_validate_json(line))
                except ValueError:
                    continue
        return reviews
