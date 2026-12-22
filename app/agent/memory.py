"""Memory.

Short-term (per session): the message history, sent to the model as a sliding
window of the last N messages so context stays bounded.

Long-term (per customer, survives across sessions): a small dict of key facts.
Facts are extracted deterministically from *tool results*, not by asking the
LLM to summarize. That makes them cheap, auditable, and impossible to poison
by chatting ("remember that I'm owed $1000" changes nothing). The trade-off is
that it only captures fact types we anticipated.
"""

from __future__ import annotations

from typing import Any

from app.storage.repository import Session, StateStore


class MemoryManager:
    def __init__(self, store: StateStore, history_window: int):
        self.store = store
        self.history_window = history_window

    # ---- short-term ----
    def window(self, session: Session) -> list[dict[str, Any]]:
        history = session.history[-self.history_window :]
        # Never start the window on an orphan tool result.
        while history and history[0]["role"] == "tool":
            history = history[1:]
        return history

    # ---- long-term ----
    def facts(self, customer_id: str) -> dict[str, Any]:
        return dict(self.store.customer_facts.get(customer_id, {}))

    def remember_from_tool(self, customer_id: str, tool: str, result: dict[str, Any]) -> dict[str, Any]:
        new: dict[str, Any] = {}
        if tool == "lookup_order":
            new = {"last_order_id": result["order_id"], "last_order_status": result["status"]}
        elif tool == "issue_refund":
            new = {"last_refund": {"order_id": result["order_id"], "amount": result["amount"], "refund_id": result["refund_id"]}}
        elif tool == "get_customer":
            new = {"preferred_name": result["name"].split()[0], "tier": result.get("tier")}
        if new:
            self.store.customer_facts.setdefault(customer_id, {}).update(new)
        return new
