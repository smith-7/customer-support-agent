"""Tool registry.

Each tool declares its own name, description, argument model (Pydantic, which
gives us the JSON schema for free) and handler. The orchestrator only talks to
the registry, so adding a tool means registering it; the loop never changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel

from app.storage.repository import Repository


class ToolError(Exception):
    """An expected, customer-safe tool failure (e.g. order not found)."""


@dataclass
class ToolContext:
    customer_id: str
    repo: Repository
    idempotency_key: str = ""


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], dict[str, Any]]
    sensitive: bool = False  # sensitive tools always go through the policy engine's strict rules
    tags: list[str] = field(default_factory=list)

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.args_model.model_json_schema()}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]
