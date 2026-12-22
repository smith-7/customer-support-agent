"""Deterministic policy engine.

The LLM proposes a tool call; this code decides whether it may run. Nothing
here depends on what the model says, so a jailbroken model still cannot move
money it isn't allowed to.

Outcomes: ALLOW, REQUIRE_APPROVAL (pause for a human), DENY (with a reason the
model can relay to the customer).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.storage.repository import Repository


class Verdict(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass
class PolicyDecision:
    verdict: Verdict
    reason: str
    rule: str


class PolicyEngine:
    def __init__(self, refund_approval_threshold: float):
        self.refund_approval_threshold = refund_approval_threshold

    def evaluate(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        customer_id: str,
        repo: Repository,
        risk_level: str = "normal",
        human_approved: bool = False,
    ) -> PolicyDecision:
        if tool == "get_customer" and args.get("customer_id") != customer_id:
            return PolicyDecision(Verdict.DENY, "you can only view your own account", "own_account_only")

        if tool == "issue_refund":
            return self._refund(args, customer_id, repo, risk_level, human_approved)

        return PolicyDecision(Verdict.ALLOW, "no policy restrictions", "default_allow")

    def _refund(self, args, customer_id, repo, risk_level, human_approved) -> PolicyDecision:
        amount = float(args["amount"])
        order = repo.orders.get(args["order_id"])

        # Hard rules: never overridable, not even by a human approver.
        if order is None or order["customer_id"] != customer_id:
            return PolicyDecision(Verdict.DENY, "order not found on this account", "order_ownership")
        remaining = round(order["total"] - order["refunded"], 2)
        if remaining <= 0:
            return PolicyDecision(Verdict.DENY, "this order has already been fully refunded", "already_refunded")
        if amount <= 0:
            return PolicyDecision(Verdict.DENY, "refund amount must be greater than zero", "positive_amount")
        if amount > remaining:
            return PolicyDecision(
                Verdict.DENY, f"amount exceeds the refundable balance of ${remaining:.2f}", "max_refundable"
            )

        if human_approved:
            return PolicyDecision(Verdict.ALLOW, "approved by human reviewer", "human_approved")

        # Soft rules: route to a human.
        if amount > self.refund_approval_threshold:
            return PolicyDecision(
                Verdict.REQUIRE_APPROVAL,
                f"refunds over ${self.refund_approval_threshold:.2f} need human approval",
                "approval_threshold",
            )
        if risk_level == "elevated":
            return PolicyDecision(
                Verdict.REQUIRE_APPROVAL, "session flagged after a prompt-injection attempt", "elevated_risk"
            )
        return PolicyDecision(Verdict.ALLOW, "within auto-approval limits", "auto_approve")
