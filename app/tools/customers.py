"""get_customer: read the authenticated customer's own profile."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import Tool, ToolContext, ToolError


class GetCustomerArgs(BaseModel):
    customer_id: str = Field(pattern=r"^CUST-\d{3}$", description="Customer id, e.g. CUST-001")


def get_customer(ctx: ToolContext, args: GetCustomerArgs) -> dict[str, Any]:
    # The policy engine already blocks other customers' ids; this is defence in depth.
    if args.customer_id != ctx.customer_id:
        raise ToolError("not authorized for this customer")
    customer = ctx.repo.customers.get(args.customer_id)
    if customer is None:
        raise ToolError("customer not found")
    return dict(customer)


TOOL = Tool(
    name="get_customer",
    description="Get the authenticated customer's profile (name, contact details, tier).",
    args_model=GetCustomerArgs,
    handler=get_customer,
)
