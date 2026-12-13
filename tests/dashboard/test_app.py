from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.evals.datasets import RetrievalExample
from src.evals.retrieval_eval import run_alpha_sweep
from src.evals.storage import ResultsStore
from src.rag.search import SearchResult

APP = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")


def _search(query: str, k: int = 5, alpha: float = 0.5) -> list[SearchResult]:
    return [SearchResult("c", "p1", "t", None, 1.0, 1.0, 1.0)]


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    traces = tmp_path / "traces"
    traces.mkdir()
    (traces / "llm_calls.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-12T00:00:00+00:00", "model": "m",
                    "tokens": {"input": 10, "output": 5}, "latency_s": 1.2}) + "\n"
    )
    results = tmp_path / "results"
    reports = run_alpha_sweep([RetrievalExample(query="q", relevant_ids=["p1"])], _search, alphas=(0.0, 1.0))
    ResultsStore(results).save("retrieval_sweep", reports, {"k": 5})

    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["traces_dir"] = str(traces)
    at.session_state["results_dir"] = str(results)
    at.session_state["metadata_path"] = str(tmp_path / "metadata.jsonl")
    at.session_state["parsed_dir"] = str(tmp_path / "parsed")
    return at


def test_dashboard_renders_without_api_key(app: AppTest) -> None:
    app.run()
    assert not app.exception
    assert len(app.tabs) == 5
    # Ask is disabled without credentials.
    assert app.button[0].disabled
    # Traces tab picked up the LLM call; evals tab rendered the sweep table.
    assert any(m.label == "LLM calls" and m.value == "1" for m in app.metric)
    assert len(app.dataframe) >= 1


def test_hosted_demo_locks_settings_and_gates_ask(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    app.run()
    assert not app.exception
    # No editable model or path fields; the Ask tab shows a password box instead.
    labels = [t.label for t in app.text_input]
    assert not {"Writer model", "Checker model", "Metadata file"} & set(labels)
    pw = labels.index("Demo password")
    app.text_area[0].input("What is in the corpus?").run()
    assert app.button[0].disabled
    app.text_input[pw].input("wrong").run()
    assert app.button[0].disabled and app.error
    app.text_input[pw].input("s3cret").run()
    assert not app.button[0].disabled


def test_evals_tab_shows_ablations_from_demo_snapshot(app: AppTest) -> None:
    # The committed snapshot the hosted demo serves: single vs team and verifier off/on.
    app.session_state["results_dir"] = str(Path(APP).parents[1] / "demo" / "results")
    app.run()
    assert not app.exception
    assert "Ablations" in [s.value for s in app.subheader]
    labels = {m.label for m in app.metric}
    assert {"Faithfulness, on", "Unsupported claims, on", "Claims, on"} <= labels
    # The headline agent run is the gold-set eval, not the newest comparison run.
    assert "topical_gold" in app.selectbox(key="agent_run").value.meta["dataset"]
