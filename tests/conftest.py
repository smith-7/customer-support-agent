"""Shared fixtures. Every test builds a fresh app, so no state leaks between tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers import LLMProvider


def make_client(provider: LLMProvider | None = None, registry=None, **overrides: Any) -> TestClient:
    settings = replace(Settings(llm_provider="mock"), **overrides)
    return TestClient(create_app(settings=settings, provider=provider, registry=registry))


def send(client: TestClient, message: str, session: str = "s1", customer: str | None = "CUST-001") -> dict[str, Any]:
    resp = client.post(f"/sessions/{session}/messages", json={"message": message, "customer_id": customer})
    assert resp.status_code == 200, resp.text
    return resp.json()


def trace(client: TestClient, session: str = "s1") -> list[dict[str, Any]]:
    return client.get(f"/sessions/{session}/trace").json()["events"]


def events(client: TestClient, type_: str, session: str = "s1") -> list[dict[str, Any]]:
    return [e for e in trace(client, session) if e["type"] == type_]


def agent(client: TestClient):
    return client.app.state.agent


def final(answer: str) -> dict[str, Any]:
    return {"action": "final_answer", "rationale": "done", "answer": answer}


def call(tool: str, **arguments: Any) -> dict[str, Any]:
    return {"action": "tool_call", "rationale": "need data", "tool": tool, "arguments": arguments}


@pytest.fixture
def client() -> TestClient:
    return make_client()
