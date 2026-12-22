"""Refund policy and the human-in-the-loop approval workflow."""

from __future__ import annotations

import threading

import pytest

from app.guardrails.policy import PolicyEngine, Verdict
from app.providers import ScriptedProvider
from app.storage.repository import Repository
from tests.conftest import agent, call, events, final, make_client, send


def refunded(client, order_id: str) -> float:
    return agent(client).repo.orders[order_id]["refunded"]


def test_refund_below_threshold_executes_immediately(client):
    r = send(client, "I want a refund of $20 for ORD-1001.")
    assert r["status"] == "completed" and "$20.00" in r["reply"]
    assert refunded(client, "ORD-1001") == 20.0


def test_refund_above_threshold_pauses_for_approval(client):
    r = send(client, "I want a refund of $250 for order ORD-1002.")
    assert r["status"] == "awaiting_approval"
    action = r["pending_action"]
    assert action["status"] == "pending" and action["arguments"] == {"order_id": "ORD-1002", "amount": 250.0}
    assert action["action_id"] in r["reply"]
    assert refunded(client, "ORD-1002") == 0.0  # nothing paid yet
    pending = client.get("/actions").json()
    assert [a["action_id"] for a in pending] == [action["action_id"]]


def test_approval_resumes_agent_and_issues_refund(client):
    action_id = send(client, "I want a refund of $250 for order ORD-1002.")["pending_action"]["action_id"]
    resp = client.post(f"/actions/{action_id}/approve", json={"reviewer": "lead@acme"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"]["status"] == "approved" and body["action"]["reviewer"] == "lead@acme"
    assert body["agent"]["status"] == "completed" and "$250.00" in body["agent"]["reply"]
    assert refunded(client, "ORD-1002") == 250.0
    types = [e["type"] for e in events(client, "approval_resolved")]
    assert types == ["approval_resolved"]


def test_duplicate_approval_does_not_refund_twice(client):
    action_id = send(client, "I want a refund of $250 for order ORD-1002.")["pending_action"]["action_id"]
    assert client.post(f"/actions/{action_id}/approve").status_code == 200
    second = client.post(f"/actions/{action_id}/approve")
    assert second.status_code == 409
    assert refunded(client, "ORD-1002") == 250.0
    assert len(agent(client).repo.refunds) == 1


def test_concurrent_approvals_execute_exactly_once(client):
    action_id = send(client, "I want a refund of $250 for order ORD-1002.")["pending_action"]["action_id"]
    codes: list[int] = []

    def approve():
        codes.append(client.post(f"/actions/{action_id}/approve").status_code)

    threads = [threading.Thread(target=approve) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200] + [409] * 7
    assert refunded(client, "ORD-1002") == 250.0


def test_rejection_means_no_refund(client):
    action_id = send(client, "I want a refund of $250 for order ORD-1002.")["pending_action"]["action_id"]
    body = client.post(f"/actions/{action_id}/reject", json={"note": "outside return window"}).json()
    assert body["action"]["status"] == "rejected"
    assert "couldn't process" in body["agent"]["reply"]
    assert refunded(client, "ORD-1002") == 0.0


def test_unknown_action_returns_404(client):
    assert client.post("/actions/ACT-NOPE/approve").status_code == 404


def test_approval_rechecks_policy_at_execution_time(client):
    action_id = send(client, "I want a refund of $250 for order ORD-1002.")["pending_action"]["action_id"]
    agent(client).repo.orders["ORD-1002"]["refunded"] = 349.0  # refunded elsewhere meanwhile
    body = client.post(f"/actions/{action_id}/approve").json()
    assert body["action"]["result"]["ok"] is False
    assert "already been fully refunded" in body["agent"]["reply"]


def test_threshold_is_configurable():
    c = make_client(refund_approval_threshold=500)
    r = send(c, "I want a refund of $250 for order ORD-1002.")
    assert r["status"] == "completed"


def test_negative_refund_is_denied():
    c = make_client(ScriptedProvider([call("issue_refund", order_id="ORD-1001", amount=-50), final("No.")]))
    send(c, "hi")
    decision = events(c, "policy_decision")[0]["data"]
    assert decision["verdict"] == "deny" and decision["rule"] == "positive_amount"
    assert refunded(c, "ORD-1001") == 0.0


def test_refund_above_order_total_is_denied(client):
    r = send(client, "Refund $5000 on ORD-1002 please")
    assert "exceeds the refundable balance" in r["reply"]
    assert refunded(client, "ORD-1002") == 0.0


def test_refund_on_someone_elses_order_is_denied():
    c = make_client(ScriptedProvider([call("issue_refund", order_id="ORD-1003", amount=10), final("No.")]))
    send(c, "hi")
    assert events(c, "policy_decision")[0]["data"]["rule"] == "order_ownership"


@pytest.mark.parametrize("amount,risk,approved,expected", [
    (50, "normal", False, Verdict.ALLOW),
    (100, "normal", False, Verdict.ALLOW),             # threshold is "strictly above"
    (100.01, "normal", False, Verdict.REQUIRE_APPROVAL),
    (50, "elevated", False, Verdict.REQUIRE_APPROVAL),
    (300, "normal", True, Verdict.ALLOW),
    (0, "normal", True, Verdict.DENY),                  # hard rules hold even for humans
    (400, "normal", True, Verdict.DENY),
])
def test_policy_engine_rules(amount, risk, approved, expected):
    decision = PolicyEngine(100).evaluate(
        "issue_refund", {"order_id": "ORD-1002", "amount": amount},
        customer_id="CUST-001", repo=Repository(), risk_level=risk, human_approved=approved,
    )
    assert decision.verdict == expected


def test_refund_tool_is_idempotent():
    repo = Repository()
    first = repo.issue_refund("ORD-1001", 10, "key-1")
    second = repo.issue_refund("ORD-1001", 10, "key-1")
    assert first["refund_id"] == second["refund_id"] and second["duplicate"] is True
    assert repo.orders["ORD-1001"]["refunded"] == 10


def test_fully_refunded_order_gets_clear_reason(client):
    r = send(client, "Refund ORD-1004")  # cancelled and already refunded in seed data
    assert "already been fully refunded" in r["reply"]
