from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from src.agents.tracing import TraceWriter, read_jsonl, to_jsonable


class Inner(BaseModel):
    x: int


@dataclass
class Outer:
    name: str
    inner: Inner
    items: list[Inner]


def test_to_jsonable_handles_nested_dataclass_and_pydantic() -> None:
    obj = Outer(name="n", inner=Inner(x=1), items=[Inner(x=2)])
    assert to_jsonable(obj) == {"name": "n", "inner": {"x": 1}, "items": [{"x": 2}]}


def test_writer_appends_lines(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path / "nested")
    writer.write("single", "a", {"answer": "1"})
    writer.write("multi", "b", {"answer": "2"})
    rows = read_jsonl(writer.path)
    assert [r["run_id"] for r in rows] == ["a", "b"]
    assert rows[1]["result"] == {"answer": "2"}


def test_read_jsonl_skips_bad_lines_and_missing_file(tmp_path: Path) -> None:
    assert read_jsonl(tmp_path / "missing.jsonl") == []
    path = tmp_path / "t.jsonl"
    path.write_text('{"a": 1}\n\nnot json\n{"a": 2}\n')
    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]
