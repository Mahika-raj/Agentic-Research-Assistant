"""JSONL traces of agent runs, written for post-hoc inspection and the dashboard."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

AGENT_TRACE_FILE = "agent_runs.jsonl"
LLM_TRACE_FILE = "llm_calls.jsonl"


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


class TraceWriter:
    """Appends one JSON line per agent run to ``<traces_dir>/agent_runs.jsonl``."""

    def __init__(self, traces_dir: Path | str = Path("traces")) -> None:
        self._dir = Path(traces_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._dir / AGENT_TRACE_FILE

    def write(self, kind: str, run_id: str, result: Any) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "run_id": run_id,
            "result": to_jsonable(result),
        }
        line = json.dumps(entry, default=str) + "\n"
        with self._lock, self.path.open("a") as f:
            f.write(line)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank or corrupt lines. Missing file → []."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows
