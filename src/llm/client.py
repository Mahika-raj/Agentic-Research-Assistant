from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential


def _strip_code_fence(text: str) -> str:
    """Remove a surrounding ```json ... ``` fence, which models sometimes add around JSON."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


FALLBACK_BETA = "server-side-fallback-2026-07-01"


def response_text(response: Any) -> str:
    """Join the text blocks of a response. Models with thinking on (e.g. Claude Opus 5.5)
    put thinking blocks first, so the answer is not always ``content[0]``."""
    return "".join(b.text for b in response.content if b.type == "text")


class LLMClient:
    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 4096,
        temperature: float | None = 0.0,
        traces_dir: Path | str = Path("traces"),
        retry_wait: Any = None,
        effort: str | None = None,
        fallbacks: bool = False,
    ) -> None:
        """``temperature=None`` omits it (required on models such as Claude Opus 5.5, which
        reject sampling parameters). ``effort`` sets ``output_config.effort``. ``fallbacks``
        opts into server-side refusal fallbacks: if the model declines, the API re-runs the
        request on a fallback model within the same call (the trace logs who answered)."""
        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.effort = effort
        self.fallbacks = fallbacks
        self._traces_dir = Path(traces_dir)
        self._traces_dir.mkdir(exist_ok=True, parents=True)
        self._retry_wait = retry_wait if retry_wait is not None else wait_exponential(
            multiplier=1, min=1, max=10
        )

    def _log_call(self, model: str, tokens: dict[str, int], latency: float) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "tokens": tokens,
            "latency_s": round(latency, 4),
        }
        with (self._traces_dir / "llm_calls.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def _call_api(
        self,
        messages: list[dict],
        system: str | None,
        tools: list | None,
        tool_choice: dict[str, Any] | None = None,
    ) -> anthropic.types.Message:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        for attempt in Retrying(
            retry=retry_if_exception_type((anthropic.APIError, anthropic.RateLimitError)),
            stop=stop_after_attempt(3),
            wait=self._retry_wait,
            reraise=True,
        ):
            with attempt:
                if self.fallbacks:
                    # The installed SDK has no typed `fallbacks` argument, so it goes in the body.
                    return self._client.beta.messages.create(  # type: ignore[return-value]
                        **kwargs, betas=[FALLBACK_BETA], extra_body={"fallbacks": "default"}
                    )
                return self._client.messages.create(**kwargs)  # type: ignore[return-value]

        raise RuntimeError("unreachable")  # satisfies type checker; reraise=True ensures exception propagation

    def create_message(
        self,
        messages: list[dict],
        system: str | None = None,
        tools: list | None = None,
        tool_choice: dict[str, Any] | None = None,
    ) -> anthropic.types.Message:
        """Make one API call and return the raw Message (with retries and tracing).

        Unlike ``complete``, this exposes every content block — including all
        ``tool_use`` blocks and their ids — which an agent loop needs in order to
        send back matching ``tool_result`` blocks.
        """
        start = time.monotonic()
        response = self._call_api(messages, system, tools, tool_choice)
        latency = time.monotonic() - start
        self._log_call(
            model=response.model,
            tokens={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
            },
            latency=latency,
        )
        return response

    def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        tools: list | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | BaseModel | dict[str, Any]:
        actual_system = system

        if response_model is not None:
            schema = response_model.model_json_schema()
            json_instruction = (
                "Respond with a valid JSON object matching this schema exactly:\n"
                f"{json.dumps(schema, indent=2)}\n"
                "Return only the JSON object with no additional text or markdown."
            )
            actual_system = f"{system}\n\n{json_instruction}" if system else json_instruction

        start = time.monotonic()
        response = self._call_api(messages, actual_system, tools)
        latency = time.monotonic() - start

        self._log_call(
            model=response.model,
            tokens={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
            },
            latency=latency,
        )

        if response.stop_reason == "tool_use":
            tool_block = next(b for b in response.content if b.type == "tool_use")
            return {"type": "tool_use", "name": tool_block.name, "input": tool_block.input}

        if response.stop_reason == "refusal":
            raise RuntimeError(f"{response.model} declined the request (stop_reason=refusal)")
        text = response_text(response)

        if response_model is None:
            return text

        # Validate with up to 2 retries on failure (3 attempts total)
        for attempt_num in range(3):
            try:
                return response_model.model_validate(json.loads(_strip_code_fence(text)))
            except (json.JSONDecodeError, ValidationError) as exc:
                if attempt_num == 2:
                    raise ValueError(
                        f"Structured output validation failed after 3 attempts: {exc}"
                    ) from exc
                retry_messages: list[dict] = [
                    *messages,
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            f"The previous response was invalid. Error: {exc}. "
                            "Please respond with valid JSON matching the schema."
                        ),
                    },
                ]
                start = time.monotonic()
                response = self._call_api(retry_messages, actual_system, None)
                latency = time.monotonic() - start
                self._log_call(
                    model=response.model,
                    tokens={
                        "input": response.usage.input_tokens,
                        "output": response.usage.output_tokens,
                    },
                    latency=latency,
                )
                text = response_text(response)

        raise RuntimeError("unreachable")
