"""Orchestration loop: happy paths, structured output, repair, budget, extensibility."""

from __future__ import annotations

from pydantic import BaseModel

from app.providers import ScriptedProvider
from app.providers.base import LLMProvider, ProviderError
from app.tools import Tool, ToolError, build_default_registry
from tests.conftest import call, events, final, make_client, send, trace


# ---------- end-to-end with the rule-based mock ----------
def test_happy_path_order_lookup(client):
    r = send(client, "Where is my order ORD-1001?")
    assert r["status"] == "completed"
    assert "ORD-1001" in r["reply"] and "shipped" in r["reply"] and "2026-12-23" in r["reply"]
    tools = [e["data"]["tool"] for e in events(client, "tool_result")]
    assert tools == ["lookup_order"]


def test_unknown_order_is_handled_gracefully(client):
    r = send(client, "Where is ORD-9999?")
    assert r["status"] == "completed"
    assert "couldn't find" in r["reply"]


def test_cannot_read_another_customers_order(client):
    # ORD-1003 belongs to CUST-002; the error must look identical to "not found".
    r = send(client, "Where is ORD-1003?")
    assert "couldn't find" in r["reply"]
    assert "Camping Stove" not in str(trace(client))


def test_knowledge_base_question(client):
    r = send(client, "What is your return policy?")
    assert "30 days" in r["reply"]
    assert events(client, "tool_result")[0]["data"]["tool"] == "search_kb"


def test_greeting_needs_no_tools(client):
    r = send(client, "hello there")
    assert r["status"] == "completed" and r["steps"] == 1
    assert events(client, "tool_result") == []


def test_trace_records_rationale_and_timing(client):
    send(client, "Where is my order ORD-1001?")
    decisions = events(client, "llm_decision")
    assert decisions and all(e["data"]["rationale"] for e in decisions)
    assert all("duration_ms" in e for e in decisions + events(client, "tool_result"))
    assert events(client, "final_answer")[0]["data"]["latency_ms"] >= 0


# ---------- structured output: validation and repair ----------
def test_malformed_json_is_repaired():
    provider = ScriptedProvider(["Sure! here you go: {not json", final("Fixed answer.")])
    c = make_client(provider)
    r = send(c, "hi")
    assert r["reply"] == "Fixed answer." and r["status"] == "completed"
    assert len(events(c, "llm_invalid_output")) == 1
    # The repair prompt told the model what was wrong.
    assert "REPAIR_REQUEST" in provider.calls[1][-1]["content"]


def test_schema_violation_is_repaired():
    provider = ScriptedProvider([{"action": "final_answer"}, final("ok")])  # missing "answer"
    c = make_client(provider)
    assert send(c, "hi")["reply"] == "ok"
    assert "answer" in events(c, "llm_invalid_output")[0]["data"]["error"]


def test_code_fenced_json_is_accepted():
    c = make_client(ScriptedProvider(['```json\n{"action": "final_answer", "answer": "fenced"}\n```']))
    assert send(c, "hi")["reply"] == "fenced"


def test_repair_gives_up_after_max_attempts():
    provider = ScriptedProvider(["garbage"])
    c = make_client(provider, max_repair_attempts=2)
    r = send(c, "hi")
    assert r["status"] == "error"
    assert len(provider.calls) == 3  # first try + 2 repairs
    assert events(c, "repair_exhausted")


def test_unknown_tool_is_rejected_and_loop_recovers():
    c = make_client(ScriptedProvider([call("delete_database"), final("Sorry, I can't do that.")]))
    r = send(c, "hi")
    assert r["status"] == "completed"
    assert events(c, "tool_rejected")[0]["data"]["reason"] == "unknown_tool"
    assert events(c, "tool_result") == []


def test_invalid_tool_arguments_are_rejected():
    c = make_client(ScriptedProvider([call("lookup_order", order_id="1001; DROP TABLE"), final("bad id")]))
    send(c, "hi")
    rejected = events(c, "tool_rejected")[0]["data"]
    assert rejected["reason"] == "invalid_arguments" and "order_id" in rejected["error"]


# ---------- runaway behaviour ----------
def test_step_budget_stops_infinite_tool_loop():
    provider = ScriptedProvider([call("search_kb", query="returns")])  # repeats forever
    c = make_client(provider, max_steps=4)
    r = send(c, "hi")
    assert r["status"] == "budget_exceeded"
    assert len(provider.calls) == 4
    assert len(events(c, "tool_result")) == 1  # duplicates were not re-executed
    assert len(events(c, "loop_detected")) == 3


# ---------- failure handling ----------
class ExplodingProvider(LLMProvider):
    name = "exploding"

    def complete(self, messages, tools):
        raise ProviderError("upstream timeout")


def test_provider_outage_returns_safe_reply():
    c = make_client(ExplodingProvider())
    r = send(c, "Where is ORD-1001?")
    assert r["status"] == "error" and "team" in r["reply"]
    assert events(c, "llm_error")


class NoArgs(BaseModel):
    pass


def test_tool_crash_is_contained():
    registry = build_default_registry()

    def boom(ctx, args):
        raise RuntimeError("db connection refused at 10.0.0.5")

    registry.register(Tool("flaky_tool", "Always fails.", NoArgs, boom))
    c = make_client(ScriptedProvider([call("flaky_tool"), final("Something went wrong.")]), registry=registry)
    r = send(c, "hi")
    assert r["status"] == "completed"
    result = events(c, "tool_result")[0]["data"]
    assert result["ok"] is False and "10.0.0.5" not in result["error"]  # internals not leaked


def test_expected_tool_error_is_passed_to_model():
    registry = build_default_registry()

    def closed(ctx, args):
        raise ToolError("store is closed")

    registry.register(Tool("store_status", "Store status.", NoArgs, closed))
    provider = ScriptedProvider([call("store_status"), final("The store is closed.")])
    c = make_client(provider, registry=registry)
    send(c, "hi")
    assert "store is closed" in provider.calls[1][-1]["content"]


# ---------- extensibility ----------
class StoreHoursArgs(BaseModel):
    city: str


def test_fifth_tool_needs_no_orchestrator_changes():
    registry = build_default_registry()
    registry.register(Tool(
        name="get_store_hours",
        description="Opening hours for a city store.",
        args_model=StoreHoursArgs,
        handler=lambda ctx, args: {"city": args.city, "hours": "9am-9pm"},
    ))
    provider = ScriptedProvider([call("get_store_hours", city="Austin"), final("Austin is open 9am-9pm.")])
    c = make_client(provider, registry=registry)
    r = send(c, "When is the Austin store open?")
    assert r["reply"] == "Austin is open 9am-9pm."
    assert events(c, "tool_result")[0]["data"]["result"]["hours"] == "9am-9pm"
    # The new tool's schema was offered to the model automatically.
    assert "get_store_hours" in provider.calls[0][0]["content"]
