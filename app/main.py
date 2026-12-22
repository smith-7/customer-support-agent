"""FastAPI application.

Required endpoints:
  POST /sessions/{id}/messages   send a customer message
  GET  /sessions/{id}/trace      structured, redacted execution trace
  POST /actions/{id}/approve     approve a pending sensitive action
Extras: GET /health, GET /actions, GET /actions/{id}, POST /actions/{id}/reject
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.agent.orchestrator import AgentError, Orchestrator
from app.config import Settings
from app.guardrails.redaction import RedactingFilter
from app.providers import LLMProvider, build_provider
from app.storage.repository import Repository, StateStore
from app.tools import ToolRegistry, build_default_registry


class MessageIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    # In production this comes from the auth token, never the request body.
    customer_id: str | None = Field(default=None, pattern=r"^CUST-\d{3}$")


class ResolveIn(BaseModel):
    reviewer: str = Field(default="support-lead", max_length=100)
    note: str = Field(default="", max_length=500)


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())


def create_app(
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    registry: ToolRegistry | None = None,
) -> FastAPI:
    settings = settings or Settings()
    _configure_logging()
    provider = provider or build_provider(settings)
    registry = registry or build_default_registry()
    repo, store = Repository(), StateStore()
    agent = Orchestrator(settings, provider, registry, repo, store)

    app = FastAPI(
        title="Customer Support AI Agent",
        description="Framework-free agent runtime with tool use, memory, guardrails and human approval.",
        version="1.0.0",
    )
    app.state.agent = agent

    @app.exception_handler(AgentError)
    async def _agent_error(_: Request, exc: AgentError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "provider": provider.name, "tools": registry.names()}

    @app.post("/sessions/{session_id}/messages")
    def post_message(session_id: str, body: MessageIn) -> dict[str, Any]:
        if len(body.message) > settings.max_message_chars:
            raise HTTPException(422, "message too long")
        return asdict(agent.handle_message(session_id, body.message, body.customer_id))

    @app.get("/sessions/{session_id}/trace")
    def get_trace(session_id: str) -> dict[str, Any]:
        session = agent.get_session(session_id)
        return {
            "session_id": session.session_id,
            "customer_id": session.customer_id,
            "risk_level": session.risk_level,
            "turns": session.turn_count,
            "events": session.trace,
        }

    @app.get("/actions")
    def list_actions(status: str | None = Query(default="pending")) -> list[dict[str, Any]]:
        return [a.public() for a in store.actions.values() if status in (None, "all", a.status)]

    @app.get("/actions/{action_id}")
    def get_action(action_id: str) -> dict[str, Any]:
        action = store.actions.get(action_id)
        if action is None:
            raise HTTPException(404, f"action {action_id} not found")
        return action.public()

    @app.post("/actions/{action_id}/approve")
    def approve(action_id: str, body: ResolveIn | None = None) -> dict[str, Any]:
        body = body or ResolveIn()
        action, turn = agent.resolve_action(action_id, approve=True, reviewer=body.reviewer, note=body.note)
        return {"action": action.public(), "agent": asdict(turn)}

    @app.post("/actions/{action_id}/reject")
    def reject(action_id: str, body: ResolveIn | None = None) -> dict[str, Any]:
        body = body or ResolveIn()
        action, turn = agent.resolve_action(action_id, approve=False, reviewer=body.reviewer, note=body.note)
        return {"action": action.public(), "agent": asdict(turn)}

    return app
