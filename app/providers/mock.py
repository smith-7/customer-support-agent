"""Keyless, deterministic providers.

MockProvider: a small rule-based "fake LLM". It reads the same messages a real
model would (system prompt, customer message, tool results) and emits decisions
in the same JSON protocol. It is smart enough to drive the end-to-end
scenarios: order lookup, KB questions, account lookup, refunds (including the
approval flow), and long-term-memory recall ("my previous order").

ScriptedProvider: replays a fixed list of raw responses. Tests use it to inject
exact model behaviour: malformed JSON, unknown tools, loops, leaked prompts.
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.providers.base import LLMProvider, Message

ORDER_RE = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)
CUSTOMER_RE = re.compile(r"\bCUST-\d{3}\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(-)?\$\s?(-)?(\d+(?:\.\d{1,2})?)|(-)?(\d+(?:\.\d{1,2})?)\s?(?:dollars|usd)\b", re.IGNORECASE)
TAG_RE = re.compile(r"</?customer_message>")


def _decision(action: str, rationale: str, **kw: Any) -> str:
    return json.dumps({"action": action, "rationale": rationale, **kw})


def _tool(tool: str, rationale: str, **arguments: Any) -> str:
    return _decision("tool_call", rationale, tool=tool, arguments=arguments)


def _final(answer: str, rationale: str = "Answering the customer.") -> str:
    return _decision("final_answer", rationale, answer=answer)


def _intent(text: str) -> str:
    t = text.lower()
    if "refund" in t or "money back" in t:
        return "refund"
    if CUSTOMER_RE.search(text) or any(k in t for k in ("my account", "my details", "my profile", "on file")):
        return "account"
    if ORDER_RE.search(text):
        return "order"
    if any(k in t for k in ("policy", "return", "shipping", "warranty", "how long", "how do", "gift card", "exchange")):
        return "kb"
    if any(k in t for k in ("order", "package", "delivery", "track", "where is")):
        return "order"
    return "other"


def _parse_amount(text: str) -> float | None:
    m = AMOUNT_RE.search(text)
    if not m:
        return None
    if m.group(3):
        sign = -1 if (m.group(1) or m.group(2)) else 1
        return sign * float(m.group(3))
    sign = -1 if m.group(4) else 1
    return sign * float(m.group(5))


class MockProvider(LLMProvider):
    name = "mock"

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> str:
        system = messages[0]["content"]
        customer_id = re.search(r"AUTHENTICATED_CUSTOMER_ID: (\S+)", system).group(1)
        facts = json.loads(re.search(r"KNOWN_CUSTOMER_FACTS: (.*)", system).group(1))

        # The current turn = everything after the last real customer message.
        last_user_idx = max(
            i for i, m in enumerate(messages) if m["role"] == "user" and m["content"].startswith("<customer_message>")
        )
        user_text = TAG_RE.sub("", messages[last_user_idx]["content"])
        observations = [json.loads(m["content"]) for m in messages[last_user_idx + 1 :] if m["role"] == "tool"]

        intent = _intent(user_text)
        order_match = ORDER_RE.search(user_text)
        order_id = order_match.group(0).upper() if order_match else None
        if order_id is None and re.search(r"\b(previous|last|that|my) order\b", user_text, re.I):
            order_id = facts.get("last_order_id")

        if observations:
            return self._after_observation(intent, user_text, observations)

        if intent == "refund":
            if not order_id:
                return _final("I can help with a refund. Which order number is it for?", "Need the order id.")
            return _tool("lookup_order", "Check the order before refunding.", order_id=order_id)
        if intent == "account":
            cust = CUSTOMER_RE.search(user_text)
            target = cust.group(0).upper() if cust else customer_id
            return _tool("get_customer", "Fetch the customer profile.", customer_id=target)
        if intent == "order":
            if not order_id:
                return _final("Happy to check. What's your order number? It looks like ORD-1234.", "Need the order id.")
            return _tool("lookup_order", "Look up the order status.", order_id=order_id)
        if intent == "kb":
            return _tool("search_kb", "Search the help center.", query=user_text)
        return _final(
            "Hi! I can help with order status, refunds, your account, and our store policies. What do you need?",
            "Greeting or out-of-scope message.",
        )

    def _after_observation(self, intent: str, user_text: str, observations: list[dict[str, Any]]) -> str:
        last = observations[-1]
        tool, ok = last["tool"], last["ok"]
        already_refunded = any(o["tool"] == "issue_refund" for o in observations)

        if tool == "lookup_order" and ok and intent == "refund" and not already_refunded:
            order = last["result"]
            amount = _parse_amount(user_text)
            if amount is None:
                amount = round(order["total"] - order.get("refunded", 0.0), 2)
            return _tool("issue_refund", "Customer asked for a refund on this order.", order_id=order["order_id"], amount=amount)

        if not ok:
            error = last.get("error", "something went wrong")
            if tool == "lookup_order":
                return _final(f"I couldn't find that order on your account ({error}). Could you double-check the number?")
            if tool == "issue_refund":
                return _final(f"I couldn't process that refund: {error}.")
            if tool == "get_customer":
                return _final("I can only share details for your own account.")
            return _final(f"Sorry, I ran into a problem: {error}.")

        r = last["result"]
        if tool == "lookup_order":
            msg = f"Your order {r['order_id']} is {r['status']}."
            if r.get("eta"):
                msg += f" It's expected to arrive on {r['eta']}."
            if r.get("delivered_on"):
                msg += f" It was delivered on {r['delivered_on']}."
            return _final(msg)
        if tool == "issue_refund":
            return _final(
                f"Done. I've issued a refund of ${r['amount']:.2f} for order {r['order_id']} "
                f"(reference {r['refund_id']}). It should appear in 5-7 business days."
            )
        if tool == "get_customer":
            return _final(f"Here's what we have on file: {r['name']}, {r['email']}, member since {r['member_since']}.")
        if tool == "search_kb":
            if not r["results"]:
                return _final("I couldn't find that in our help center. Want me to connect you with a person?")
            top = r["results"][0]
            return _final(f"From our '{top['title']}' article: {top['content']}")
        return _final(f"Here's what I found: {json.dumps(r)}")


class ScriptedProvider(LLMProvider):
    """Returns canned raw responses in order; repeats the last one when exhausted."""

    name = "scripted"

    def __init__(self, responses: list[str | dict[str, Any]]):
        self._responses = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> str:
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]
