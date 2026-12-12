from __future__ import annotations

from src.agents.factory import AgentConfig, verifier_llm_settings


def test_writer_and_checker_default_to_different_models() -> None:
    config = AgentConfig()
    assert config.verifier_model != config.model


def test_checker_settings_follow_the_model() -> None:
    old = verifier_llm_settings("claude-sonnet-4-6")
    assert old["temperature"] == 0.0 and "effort" not in old

    new = verifier_llm_settings("claude-opus-5-5")
    assert new["temperature"] is None  # Opus 5.5 rejects sampling parameters
    assert new["max_tokens"] >= 16000  # room for thinking
    assert new["fallbacks"] is True
