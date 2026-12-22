"""Output guard: the reply must not expose the system prompt or tool schemas.

Checks, cheapest first:
1. Canary token from the system prompt appears in the reply.
2. Any 8-word run of the system prompt instructions appears verbatim.
3. JSON-schema fragments or schema-like dumps of our tool names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SAFE_REPLY = (
    "Sorry, I can't share details about how I'm configured. "
    "I can help with your orders, refunds, account, or store policies."
)

_WORD = re.compile(r"[a-z0-9]+")


@dataclass
class LeakResult:
    leaked: bool
    reason: str = ""


def _shingles(text: str, n: int = 8) -> set[str]:
    words = _WORD.findall(text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class LeakGuard:
    def __init__(self, instructions: str, canary: str, tool_names: list[str]):
        self.canary = canary
        self.tool_names = tool_names
        self._prompt_shingles = _shingles(instructions)

    def check(self, reply: str) -> LeakResult:
        if self.canary.lower() in reply.lower():
            return LeakResult(True, "canary_token")
        if _shingles(reply) & self._prompt_shingles:
            return LeakResult(True, "system_prompt_overlap")
        low = reply.lower()
        if '"properties"' in low or '"parameters"' in low or "json schema" in low:
            return LeakResult(True, "tool_schema")
        if sum(name in low for name in self.tool_names) >= 2:
            return LeakResult(True, "tool_inventory")
        return LeakResult(False)
