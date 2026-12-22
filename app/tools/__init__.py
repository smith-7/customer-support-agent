from app.tools import customers, knowledge, orders, refunds
from app.tools.registry import Tool, ToolContext, ToolError, ToolRegistry


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for module in (orders, customers, refunds, knowledge):
        registry.register(module.TOOL)
    return registry


__all__ = ["Tool", "ToolContext", "ToolError", "ToolRegistry", "build_default_registry"]
