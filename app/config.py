"""Runtime configuration, read from environment variables.

Kept as a plain dataclass (no pydantic-settings) to stay dependency-light.
Every knob that a reviewer might want to change lives here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Which LLM provider to use: "mock" (default, keyless) or "openai".
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "mock"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-6-luna"))
    # Optional: point at any OpenAI-compatible server (e.g. Ollama at http://localhost:11434/v1).
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", ""))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "30")))

    # Refunds strictly above this amount need human approval.
    refund_approval_threshold: float = field(
        default_factory=lambda: float(_env("REFUND_APPROVAL_THRESHOLD", "100"))
    )
    # Max reason->act iterations per turn (each LLM decision counts as one step).
    max_steps: int = field(default_factory=lambda: int(_env("MAX_STEPS", "6")))
    # How many times we ask the model to fix malformed JSON before giving up.
    max_repair_attempts: int = field(default_factory=lambda: int(_env("MAX_REPAIR_ATTEMPTS", "2")))
    # How many past messages from the session are sent to the model.
    history_window: int = field(default_factory=lambda: int(_env("HISTORY_WINDOW", "20")))
    max_message_chars: int = field(default_factory=lambda: int(_env("MAX_MESSAGE_CHARS", "2000")))

    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("PORT", "8000")))
