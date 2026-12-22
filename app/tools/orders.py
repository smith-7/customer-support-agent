"""lookup_order: read an order that belongs to the authenticated customer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import Tool, ToolContext, ToolError


class LookupOrderArgs(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d{4}$", description="Order id, e.g. ORD-1001")


def lookup_order(ctx: ToolContext, args: LookupOrderArgs) -> dict[str, Any]:
    order = ctx.repo.orders.get(args.order_id)
    # Same message for "doesn't exist" and "someone else's", so ids can't be probed.
    if order is None or order["customer_id"] != ctx.customer_id:
        raise ToolError(f"order {args.order_id} not found")
    return {k: v for k, v in order.items() if k != "customer_id"}


TOOL = Tool(
    name="lookup_order",
    description="Get status, items, total and delivery info for one of the customer's orders.",
    args_model=LookupOrderArgs,
    handler=lookup_order,
)
