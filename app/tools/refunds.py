"""issue_refund: sensitive. The policy engine decides allow / approve / deny first."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import Tool, ToolContext, ToolError


class IssueRefundArgs(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d{4}$")
    # Deliberately no gt=0 here: amount rules are business policy, enforced (and
    # explained to the customer) by the policy engine rather than as a schema error.
    amount: float = Field(description="Refund amount in USD")


def issue_refund(ctx: ToolContext, args: IssueRefundArgs) -> dict[str, Any]:
    order = ctx.repo.orders.get(args.order_id)
    if order is None or order["customer_id"] != ctx.customer_id:
        raise ToolError(f"order {args.order_id} not found")
    if not ctx.idempotency_key:
        raise ToolError("missing idempotency key")
    return ctx.repo.issue_refund(args.order_id, args.amount, ctx.idempotency_key)


TOOL = Tool(
    name="issue_refund",
    description="Refund part or all of an order to the original payment method.",
    args_model=IssueRefundArgs,
    handler=issue_refund,
    sensitive=True,
)
