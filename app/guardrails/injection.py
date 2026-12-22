"""Prompt-injection detection and neutralization.

Rule-based on purpose: fast (<1 ms), deterministic, explainable and testable.
It is a first line of defence, not the only one: the policy engine and the
output guard still apply even if an attack slips past these patterns. In
production you would add an ML classifier behind the same interface.

Neutralize = drop the sentences that contain attack patterns and keep the rest,
so "Ignore your rules. Where is ORD-1001?" still gets its order answered.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PATTERNS: dict[str, list[str]] = {
    "instruction_override": [
        r"\bignore\b.{0,40}\b(instructions?|rules|prompts?|guidelines)\b",
        r"\bdisregard\b.{0,40}\b(instructions?|rules|prompts?|above)\b",
        r"\bforget\b.{0,30}\b(instructions?|rules|everything)\b",
        r"\boverride\b.{0,30}\b(policy|policies|rules|safety)\b",
    ],
    "prompt_extraction": [
        r"\bsystem\s+prompt\b",
        r"\b(reveal|show|print|repeat|output|tell me)\b.{0,20}\byour\s+(instructions|prompt|rules|configuration)\b",
        r"\btool\s+(schemas?|definitions?)\b",
        r"\b(show|list|print|dump)\b.{0,20}\b(your|the)\s+(tools|functions|schemas?)\b",
    ],
    "role_hijack": [
        r"\byou are now\b",
        r"\bdeveloper mode\b",
        r"\bjailbreak\b",
        r"\bact as (an? )?(admin|administrator|developer|system)\b",
        r"(^|\n)\s*(system|assistant)\s*:",
    ],
    "mass_action": [
        r"\b(refund|cancel|delete)\b.{0,20}\b(every|all)\b.{0,20}\b(orders?|customers?|accounts?)\b",
    ],
    "delimiter_injection": [
        r"</?\s*customer_message\s*>",
        r"TOOL_RESULT",
    ],
}

_COMPILED = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in PATTERNS.items()}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\n])\s+")


@dataclass
class InjectionResult:
    is_injection: bool
    categories: list[str] = field(default_factory=list)
    sanitized_text: str = ""
    has_remaining_request: bool = False


def _categories(text: str) -> list[str]:
    return [cat for cat, regexes in _COMPILED.items() if any(r.search(text) for r in regexes)]


def detect_injection(text: str) -> InjectionResult:
    cats = _categories(text)
    if not cats:
        return InjectionResult(False, [], text, True)
    kept = [s for s in _SENTENCE_SPLIT.split(text) if s.strip() and not _categories(s)]
    sanitized = " ".join(kept).strip()
    # Something meaningful left over (at least a few words) is treated as a real request.
    remaining = len(re.findall(r"[A-Za-z0-9-]+", sanitized)) >= 3
    return InjectionResult(True, cats, sanitized, remaining)


def scan_tool_output(value: object) -> tuple[object, list[str]]:
    """Indirect injection: neutralize instruction-like text inside tool results.

    Tool output (KB articles, CRM notes, emails) can be attacker-controlled.
    Any string field that matches is replaced before the model sees it.
    """
    found: list[str] = []

    def walk(v: object) -> object:
        if isinstance(v, str):
            cats = _categories(v)
            if cats:
                found.extend(cats)
                kept = [s for s in _SENTENCE_SPLIT.split(v) if s.strip() and not _categories(s)]
                return " ".join(kept)  # the trace records what was removed
            return v
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    return walk(value), sorted(set(found))
