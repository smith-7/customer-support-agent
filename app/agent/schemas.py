"""The decision protocol between the model and the orchestrator.

Every model response must be one JSON object, either a tool call or a final
answer. parse_decision is tolerant of common formatting noise (code fences,
text around the JSON) but strict about structure.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError


class ToolCallDecision(BaseModel):
    action: Literal["tool_call"]
    rationale: str = Field(default="", max_length=500)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class FinalAnswerDecision(BaseModel):
    action: Literal["final_answer"]
    rationale: str = Field(default="", max_length=500)
    answer: str = Field(min_length=1, max_length=4000)


Decision = Annotated[Union[ToolCallDecision, FinalAnswerDecision], Field(discriminator="action")]
_ADAPTER: TypeAdapter[Decision] = TypeAdapter(Decision)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class DecisionError(ValueError):
    """The model output could not be turned into a valid decision."""


def parse_decision(raw: str) -> ToolCallDecision | FinalAnswerDecision:
    text = _FENCE.sub("", raw.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise DecisionError("response did not contain a JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise DecisionError(f"invalid JSON: {exc.msg} at position {exc.pos}") from exc
    try:
        return _ADAPTER.validate_python(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"]) or "root"
        raise DecisionError(f"schema violation at '{loc}': {first['msg']}") from exc
