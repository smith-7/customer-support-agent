"""The LLMProvider interface.

The orchestrator only depends on this contract. A provider receives the
conversation (system prompt first) plus the tool schemas, and returns the raw
text the model produced. Parsing and validating that text is the
orchestrator's job, not the provider's, so every provider gets the same
validation and repair logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

# A message is {"role": "system" | "user" | "assistant" | "tool", "content": str, ...}
Message = dict[str, Any]


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> str:
        """Return the model's raw text response (expected to be one JSON object)."""


class ProviderError(RuntimeError):
    """Raised when the provider itself fails (network, auth, timeout)."""
