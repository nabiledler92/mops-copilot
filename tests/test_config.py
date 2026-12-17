import pytest

from mops_copilot.config import DEFAULT_MODEL, load_settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_MODEL", "LANGSMITH_PROJECT", "MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    s = load_settings()
    assert s.anthropic_model == DEFAULT_MODEL
    assert s.langsmith_project == "mops-copilot-dev"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    assert load_settings().anthropic_model == "claude-haiku-5-5"
