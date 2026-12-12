from __future__ import annotations

import json
from unittest.mock import MagicMock, call

import httpx
import pytest
from pydantic import BaseModel
from tenacity import wait_none

from src.llm.client import LLMClient


def _make_text_response(text: str = "Hello", model: str = "claude-sonnet-4-6") -> MagicMock:
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.model = model
    response.usage.input_tokens = 10
    response.usage.output_tokens = 5
    block = MagicMock()
    block.type = "text"
    block.text = text
    response.content = [block]
    return response


def _make_tool_response(name: str, input: dict) -> MagicMock:
    response = MagicMock()
    response.stop_reason = "tool_use"
    response.model = "claude-sonnet-4-6"
    response.usage.input_tokens = 10
    response.usage.output_tokens = 5
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.input = input
    response.content = [block]
    return response


def _make_client(monkeypatch, tmp_path, mock_anthropic: MagicMock) -> LLMClient:
    monkeypatch.setattr("anthropic.Anthropic", lambda: mock_anthropic)
    return LLMClient(traces_dir=tmp_path, retry_wait=wait_none())


# ---------------------------------------------------------------------------
# Basic completion
# ---------------------------------------------------------------------------

def test_basic_completion(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response("Paris")

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    result = client.complete([{"role": "user", "content": "What is the capital of France?"}])

    assert result == "Paris"
    mock_anthropic.messages.create.assert_called_once()


def test_basic_completion_passes_system(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response("ok")

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    client.complete(
        [{"role": "user", "content": "hi"}],
        system="You are a helpful assistant.",
    )

    _, kwargs = mock_anthropic.messages.create.call_args
    assert "You are a helpful assistant." in kwargs["system"]


def test_tool_use_response(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_tool_response(
        "search", {"query": "climate change"}
    )

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    result = client.complete([{"role": "user", "content": "Search for climate change"}])

    assert result == {"type": "tool_use", "name": "search", "input": {"query": "climate change"}}


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------

class _City(BaseModel):
    name: str
    country: str


def test_structured_output_valid(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response(
        json.dumps({"name": "Paris", "country": "France"})
    )

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    result = client.complete(
        [{"role": "user", "content": "Give me a city"}],
        response_model=_City,
    )

    assert isinstance(result, _City)
    assert result.name == "Paris"
    assert result.country == "France"


def test_structured_output_injects_json_instruction(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response(
        json.dumps({"name": "Berlin", "country": "Germany"})
    )

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    client.complete([{"role": "user", "content": "city?"}], response_model=_City)

    _, kwargs = mock_anthropic.messages.create.call_args
    assert "JSON" in kwargs["system"]
    assert "name" in kwargs["system"]


# ---------------------------------------------------------------------------
# Retry on transient API error
# ---------------------------------------------------------------------------

def test_retry_on_transient_error(monkeypatch, tmp_path):
    import anthropic as ant

    mock_anthropic = MagicMock()
    _req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    transient = ant.APIConnectionError(request=_req)
    success = _make_text_response("Retried successfully")
    mock_anthropic.messages.create.side_effect = [transient, success]

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    result = client.complete([{"role": "user", "content": "hi"}])

    assert result == "Retried successfully"
    assert mock_anthropic.messages.create.call_count == 2


def test_retry_exhausted_raises(monkeypatch, tmp_path):
    import anthropic as ant

    mock_anthropic = MagicMock()
    _req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    transient = ant.APIConnectionError(request=_req)
    mock_anthropic.messages.create.side_effect = [transient, transient, transient]

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    with pytest.raises(ant.APIConnectionError):
        client.complete([{"role": "user", "content": "hi"}])

    assert mock_anthropic.messages.create.call_count == 3


# ---------------------------------------------------------------------------
# Schema validation failure path
# ---------------------------------------------------------------------------

def test_schema_validation_failure_retries_and_raises(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response("not valid json at all")

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    with pytest.raises(ValueError, match="validation failed"):
        client.complete(
            [{"role": "user", "content": "Give me a city"}],
            response_model=_City,
        )

    # 3 total calls: initial + 2 validation retries
    assert mock_anthropic.messages.create.call_count == 3


def test_schema_validation_succeeds_on_second_attempt(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    bad = _make_text_response("oops not json")
    good = _make_text_response(json.dumps({"name": "Rome", "country": "Italy"}))
    mock_anthropic.messages.create.side_effect = [bad, good]

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    result = client.complete(
        [{"role": "user", "content": "Give me a city"}],
        response_model=_City,
    )

    assert isinstance(result, _City)
    assert result.name == "Rome"
    assert mock_anthropic.messages.create.call_count == 2


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def test_call_logged_to_jsonl(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response("logged")

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    client.complete([{"role": "user", "content": "hi"}])

    log_path = tmp_path / "llm_calls.jsonl"
    assert log_path.exists()
    entry = json.loads(log_path.read_text().strip())
    assert entry["model"] == "claude-sonnet-4-6"
    assert entry["tokens"] == {"input": 10, "output": 5}
    assert "timestamp" in entry
    assert "latency_s" in entry


# ---------------------------------------------------------------------------
# create_message — raw Message for agent loops
# ---------------------------------------------------------------------------

def test_create_message_returns_raw_response_and_passes_tool_choice(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    response = _make_tool_response("search_papers", {"query": "q"})
    mock_anthropic.messages.create.return_value = response

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    tools = [{"name": "search_papers", "description": "d", "input_schema": {"type": "object"}}]
    result = client.create_message(
        [{"role": "user", "content": "hi"}], system="sys", tools=tools, tool_choice={"type": "none"}
    )

    assert result is response
    kwargs = mock_anthropic.messages.create.call_args.kwargs
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == {"type": "none"}
    assert kwargs["system"] == "sys"
    assert (tmp_path / "llm_calls.jsonl").read_text().count("\n") == 1


def test_create_message_omits_tool_choice_by_default(monkeypatch, tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_text_response()

    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    client.create_message([{"role": "user", "content": "hi"}])

    assert "tool_choice" not in mock_anthropic.messages.create.call_args.kwargs


# ---------------------------------------------------------------------------
# Thinking models (e.g. Claude Opus 5.5 as the verifier's judge)
# ---------------------------------------------------------------------------

def test_thinking_model_request_and_text_extraction(monkeypatch, tmp_path):
    response = _make_text_response("Paris", model="claude-opus-5-5")
    thinking = MagicMock()
    thinking.type = "thinking"
    thinking.thinking = ""
    response.content = [thinking, *response.content]
    mock_anthropic = MagicMock()
    mock_anthropic.beta.messages.create.return_value = response
    monkeypatch.setattr("anthropic.Anthropic", lambda: mock_anthropic)
    client = LLMClient(model="claude-opus-5-5", temperature=None, effort="medium", fallbacks=True,
                       traces_dir=tmp_path, retry_wait=wait_none())

    assert client.complete([{"role": "user", "content": "Capital of France?"}]) == "Paris"
    mock_anthropic.messages.create.assert_not_called()
    _, kwargs = mock_anthropic.beta.messages.create.call_args
    assert "temperature" not in kwargs
    assert kwargs["output_config"] == {"effort": "medium"}
    assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
    assert kwargs["extra_body"] == {"fallbacks": "default"}


def test_refusal_raises(monkeypatch, tmp_path):
    response = _make_text_response("")
    response.stop_reason = "refusal"
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = response
    client = _make_client(monkeypatch, tmp_path, mock_anthropic)
    with pytest.raises(RuntimeError, match="refusal"):
        client.complete([{"role": "user", "content": "hi"}])
