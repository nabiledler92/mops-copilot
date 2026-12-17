"""Settings read from environment variables. Keys never live in code."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class Settings:
    anthropic_model: str
    langsmith_project: str
    max_tokens: int


def load_settings() -> Settings:
    """Load settings from the environment (and a local .env file if present)."""
    load_dotenv()
    return Settings(
        anthropic_model=os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "mops-copilot-dev"),
        max_tokens=int(os.getenv("MAX_TOKENS", "16000")),
    )
