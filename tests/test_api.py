"""HTTP contract."""

from __future__ import annotations

from tests.conftest import send


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["provider"] == "mock"
    assert set(body["tools"]) == {"lookup_order", "get_customer", "issue_refund", "search_kb"}


def test_new_session_requires_customer_id(client):
    assert client.post("/sessions/x/messages", json={"message": "hi"}).status_code == 400


def test_unknown_customer_is_rejected(client):
    resp = client.post("/sessions/x/messages", json={"message": "hi", "customer_id": "CUST-999"})
    assert resp.status_code == 404


def test_existing_session_does_not_need_customer_id(client):
    send(client, "hello")
    assert client.post("/sessions/s1/messages", json={"message": "hi again"}).status_code == 200


def test_message_validation(client):
    assert client.post("/sessions/x/messages", json={"message": "", "customer_id": "CUST-001"}).status_code == 422
    too_long = "a" * 2001
    assert client.post("/sessions/x/messages", json={"message": too_long, "customer_id": "CUST-001"}).status_code == 422


def test_trace_for_unknown_session_is_404(client):
    assert client.get("/sessions/nope/trace").status_code == 404


def test_trace_shape(client):
    send(client, "Where is my order ORD-1001?")
    body = client.get("/sessions/s1/trace").json()
    assert body["customer_id"] == "CUST-001" and body["turns"] == 1
    types = [e["type"] for e in body["events"]]
    assert types[0] == "user_message" and types[-1] == "final_answer"
    assert {"llm_decision", "policy_decision", "tool_result"} <= set(types)


def test_trace_never_contains_system_prompt(client):
    send(client, "Where is my order ORD-1001?")
    assert "AVAILABLE_TOOLS" not in client.get("/sessions/s1/trace").text
