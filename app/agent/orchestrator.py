"""The agent loop.

    customer message
        -> input guard (injection detect / neutralize)
        -> loop up to MAX_STEPS:
             model decides (validated JSON, repair on failure)
             final answer?  -> output guard (leak check) -> reply
             tool call?     -> registry lookup -> arg validation -> loop check
                            -> policy engine (allow / approve / deny)
                            -> execute (timed) -> scan output -> update memory
                            -> observation goes back to the model
        -> budget exhausted -> safe fallback reply

The model proposes; this code disposes. Every decision is traced.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.agent.memory import MemoryManager
from app.agent.prompts import BASE_INSTRUCTIONS, CANARY, build_system_prompt, wrap_user_message
from app.agent.schemas import DecisionError, FinalAnswerDecision, ToolCallDecision, parse_decision
from app.agent.trace import Timer, Tracer
from app.config import Settings
from app.guardrails.injection import detect_injection, scan_tool_output
from app.guardrails.leakage import SAFE_REPLY, LeakGuard
from app.guardrails.policy import PolicyEngine, Verdict
from app.providers.base import LLMProvider
from app.storage.repository import PendingAction, Repository, Session, StateStore
from app.tools.registry import Tool, ToolContext, ToolError, ToolRegistry

logger = logging.getLogger("agent")

INJECTION_REPLY = (
    "I can help with your orders, refunds, account, and our store policies, "
    "but I can't act on that request. What can I help you with?"
)
FALLBACK_REPLY = "Sorry, I'm having trouble completing that right now. I've flagged this conversation for a member of our team."
BUDGET_REPLY = "I wasn't able to finish that request. I've flagged it so a member of our team can follow up with you."


# ---------- errors the API maps to HTTP codes ----------
class AgentError(Exception):
    status_code = 400


class SessionNotFound(AgentError):
    status_code = 404


class UnknownCustomer(AgentError):
    status_code = 404


class CustomerMismatch(AgentError):
    status_code = 403


class ActionNotFound(AgentError):
    status_code = 404


class ActionConflict(AgentError):
    status_code = 409


@dataclass
class TurnResult:
    session_id: str
    turn: int
    reply: str
    status: str  # completed | awaiting_approval | blocked | budget_exceeded | error
    steps: int
    latency_ms: float
    pending_action: dict[str, Any] | None = None
    security_events: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        provider: LLMProvider,
        registry: ToolRegistry,
        repo: Repository,
        store: StateStore,
    ):
        self.settings = settings
        self.provider = provider
        self.registry = registry
        self.repo = repo
        self.store = store
        self.policy = PolicyEngine(settings.refund_approval_threshold)
        self.memory = MemoryManager(store, settings.history_window)
        self.leak_guard = LeakGuard(BASE_INSTRUCTIONS, CANARY, registry.names())
        self._session_locks: dict[str, threading.Lock] = {}

    # ------------------------------------------------------------------ sessions
    def _lock_for(self, session_id: str) -> threading.Lock:
        with self.store.lock:
            return self._session_locks.setdefault(session_id, threading.Lock())

    def get_session(self, session_id: str) -> Session:
        session = self.store.sessions.get(session_id)
        if session is None:
            raise SessionNotFound(f"session {session_id} not found")
        return session

    def _get_or_create_session(self, session_id: str, customer_id: str | None) -> Session:
        with self.store.lock:
            session = self.store.sessions.get(session_id)
            if session is None:
                if not customer_id:
                    raise AgentError("customer_id is required for a new session")
                if customer_id not in self.repo.customers:
                    raise UnknownCustomer(f"customer {customer_id} not found")
                session = Session(session_id=session_id, customer_id=customer_id)
                self.store.sessions[session_id] = session
            elif customer_id and customer_id != session.customer_id:
                raise CustomerMismatch("session belongs to a different customer")
            return session

    # ------------------------------------------------------------------ public API
    def handle_message(self, session_id: str, text: str, customer_id: str | None = None) -> TurnResult:
        t0 = time.perf_counter()
        session = self._get_or_create_session(session_id, customer_id)
        with self._lock_for(session_id):
            session.turn_count += 1
            tracer = Tracer(session, session.turn_count)
            tracer.event("user_message", text=text)

            injection = detect_injection(text)
            if injection.is_injection:
                session.risk_level = "elevated"
                blocked = not injection.has_remaining_request
                tracer.event(
                    "security_event",
                    kind="prompt_injection",
                    categories=injection.categories,
                    action="blocked" if blocked else "neutralized",
                    sanitized_text=None if blocked else injection.sanitized_text,
                )
                if blocked:
                    session.history.append({"role": "user", "content": wrap_user_message("[message removed by safety filter]")})
                    session.history.append({"role": "assistant", "content": self._final_json(INJECTION_REPLY)})
                    return self._finish(session, tracer, t0, INJECTION_REPLY, "blocked", 0, security=["prompt_injection"])
                text = injection.sanitized_text

            session.history.append({"role": "user", "content": wrap_user_message(text)})
            result = self._run_loop(session, tracer, t0)
            if injection.is_injection:
                result.security_events.insert(0, "prompt_injection")
            return result

    def resolve_action(
        self, action_id: str, approve: bool, reviewer: str = "reviewer", note: str = ""
    ) -> tuple[PendingAction, TurnResult]:
        t0 = time.perf_counter()
        # Atomically claim the action so two approvals can never both execute it.
        with self.store.lock:
            action = self.store.actions.get(action_id)
            if action is None:
                raise ActionNotFound(f"action {action_id} not found")
            if action.status != "pending":
                raise ActionConflict(f"action {action_id} is already {action.status}")
            action.status = "approved" if approve else "rejected"
            action.reviewer = reviewer

        session = self.get_session(action.session_id)
        with self._lock_for(session.session_id):
            session.turn_count += 1
            tracer = Tracer(session, session.turn_count)
            tracer.event("approval_resolved", action_id=action_id, decision=action.status, reviewer=reviewer, note=note)

            base = {"tool": action.tool, "arguments": action.arguments}
            if approve:
                tool = self.registry.get(action.tool)
                args = tool.args_model.model_validate(action.arguments)
                # Re-check hard rules at execution time: state may have changed since the request.
                decision = self.policy.evaluate(
                    tool.name, args.model_dump(), customer_id=session.customer_id, repo=self.repo, human_approved=True
                )
                tracer.event("policy_decision", tool=tool.name, verdict=decision.verdict.value, rule=decision.rule, reason=decision.reason)
                if decision.verdict == Verdict.ALLOW:
                    # The action id is the idempotency key: one action, at most one refund.
                    observation = self._run_tool(session, tracer, None, tool, args, idempotency_key=action.action_id)
                else:
                    observation = {**base, "ok": False, "error": decision.reason}
            else:
                reason = "rejected by a human reviewer" + (f": {note}" if note else "")
                observation = {**base, "ok": False, "error": reason}

            action.result = {k: v for k, v in observation.items() if k != "arguments"}
            session.history.append({"role": "tool", "name": action.tool, "content": json.dumps(observation)})
            return action, self._run_loop(session, tracer, t0)

    # ------------------------------------------------------------------ the loop
    def _run_loop(self, session: Session, tracer: Tracer, t0: float) -> TurnResult:
        seen_calls: set[str] = set()
        security: list[str] = []
        for step in range(1, self.settings.max_steps + 1):
            decision = self._decide(session, tracer, step)
            if decision is None:
                session.history.append({"role": "assistant", "content": self._final_json(FALLBACK_REPLY)})
                return self._finish(session, tracer, t0, FALLBACK_REPLY, "error", step, security=security)

            if isinstance(decision, FinalAnswerDecision):
                reply = decision.answer
                leak = self.leak_guard.check(reply)
                if leak.leaked:
                    tracer.event("security_event", step, kind="output_leak", reason=leak.reason, action="reply_replaced")
                    security.append("output_leak")
                    reply = SAFE_REPLY
                session.history.append({"role": "assistant", "content": self._final_json(reply)})
                return self._finish(session, tracer, t0, reply, "completed", step, security=security)

            session.history.append({"role": "assistant", "content": decision.model_dump_json()})
            outcome = self._handle_tool_call(session, tracer, step, decision, seen_calls, security)
            if isinstance(outcome, PendingAction):
                reply = self._approval_reply(outcome)
                session.history.append({"role": "assistant", "content": self._final_json(reply)})
                return self._finish(
                    session, tracer, t0, reply, "awaiting_approval", step, pending=outcome.public(), security=security
                )
            session.history.append({"role": "tool", "name": decision.tool, "content": json.dumps(outcome)})

        tracer.event("budget_exceeded", max_steps=self.settings.max_steps)
        session.history.append({"role": "assistant", "content": self._final_json(BUDGET_REPLY)})
        return self._finish(session, tracer, t0, BUDGET_REPLY, "budget_exceeded", self.settings.max_steps, security=security)

    def _decide(self, session: Session, tracer: Tracer, step: int) -> ToolCallDecision | FinalAnswerDecision | None:
        """Ask the model for the next decision; repair malformed output up to N times."""
        schemas = self.registry.schemas()
        system = build_system_prompt(session.customer_id, self.memory.facts(session.customer_id), schemas)
        messages = [{"role": "system", "content": system}, *self.memory.window(session)]

        for attempt in range(self.settings.max_repair_attempts + 1):
            with Timer() as t:
                try:
                    raw = self.provider.complete(messages, schemas)
                except Exception as exc:  # provider outage, timeout, auth...
                    tracer.event("llm_error", step, provider=self.provider.name, error=str(exc)[:300])
                    logger.warning("provider error: %s", exc)
                    return None
            try:
                decision = parse_decision(raw)
            except DecisionError as exc:
                tracer.event(
                    "llm_invalid_output", step, t.ms, provider=self.provider.name, attempt=attempt,
                    error=str(exc), raw_preview=raw[:200],
                )
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw[:2000]},
                    {"role": "user", "content": f"REPAIR_REQUEST: your previous response was invalid ({exc}). "
                                                "Reply with exactly one JSON object in the required format."},
                ]
                continue
            tracer.event(
                "llm_decision", step, t.ms, provider=self.provider.name, attempt=attempt,
                action=decision.action, tool=getattr(decision, "tool", None), rationale=decision.rationale,
            )
            return decision
        tracer.event("repair_exhausted", step, attempts=self.settings.max_repair_attempts + 1)
        return None

    def _handle_tool_call(
        self, session: Session, tracer: Tracer, step: int, decision: ToolCallDecision,
        seen_calls: set[str], security: list[str],
    ) -> dict[str, Any] | PendingAction:
        base = {"tool": decision.tool, "arguments": decision.arguments}

        tool = self.registry.get(decision.tool)
        if tool is None:
            tracer.event("tool_rejected", step, tool=decision.tool, reason="unknown_tool")
            return {**base, "ok": False, "error": f"unknown tool '{decision.tool}'"}

        try:
            args = tool.args_model.model_validate(decision.arguments)
        except ValidationError as exc:
            first = exc.errors()[0]
            msg = f"invalid arguments: {'.'.join(map(str, first['loc'])) or 'root'}: {first['msg']}"
            tracer.event("tool_rejected", step, tool=tool.name, reason="invalid_arguments", error=msg)
            return {**base, "ok": False, "error": msg}

        args_dict = args.model_dump()
        call_key = f"{tool.name}:{json.dumps(args_dict, sort_keys=True)}"
        if call_key in seen_calls:
            tracer.event("loop_detected", step, tool=tool.name, arguments=args_dict)
            return {**base, "ok": False, "error": "duplicate call: you already have this result, use it to answer"}
        seen_calls.add(call_key)

        policy = self.policy.evaluate(
            tool.name, args_dict, customer_id=session.customer_id, repo=self.repo, risk_level=session.risk_level
        )
        tracer.event("policy_decision", step, tool=tool.name, verdict=policy.verdict.value, rule=policy.rule, reason=policy.reason)
        if policy.verdict == Verdict.DENY:
            return {**base, "ok": False, "error": policy.reason}
        if policy.verdict == Verdict.REQUIRE_APPROVAL:
            return self._create_action(session, tracer, step, tool, args_dict, policy.reason)

        idem = f"{session.session_id}:{tracer.turn}:{call_key}"
        observation = self._run_tool(session, tracer, step, tool, args, idempotency_key=idem)
        if observation.get("indirect_injection"):
            security.append("indirect_injection")
        return observation

    def _run_tool(
        self, session: Session, tracer: Tracer, step: int | None, tool: Tool, args: Any, idempotency_key: str
    ) -> dict[str, Any]:
        ctx = ToolContext(customer_id=session.customer_id, repo=self.repo, idempotency_key=idempotency_key)
        observation: dict[str, Any] = {"tool": tool.name, "arguments": args.model_dump()}
        with Timer() as t:
            try:
                result = tool.handler(ctx, args)
                observation.update(ok=True, result=result)
            except ToolError as exc:
                observation.update(ok=False, error=str(exc))
            except Exception:  # unexpected tool bug or backend outage
                logger.exception("tool %s crashed", tool.name)
                observation.update(ok=False, error="the system is temporarily unavailable")

        memory_updates: dict[str, Any] = {}
        if observation["ok"]:
            clean, categories = scan_tool_output(observation["result"])
            if categories:
                tracer.event("security_event", step, kind="indirect_injection", tool=tool.name, categories=categories,
                             action="content_removed")
                observation["result"] = clean
                observation["indirect_injection"] = True
            memory_updates = self.memory.remember_from_tool(session.customer_id, tool.name, observation["result"])

        tracer.event(
            "tool_result", step, t.ms, tool=tool.name, ok=observation["ok"],
            result=observation.get("result"), error=observation.get("error"), memory_updates=memory_updates or None,
        )
        return observation

    # ------------------------------------------------------------------ helpers
    def _create_action(
        self, session: Session, tracer: Tracer, step: int, tool: Tool, args: dict[str, Any], reason: str
    ) -> PendingAction:
        action = PendingAction(
            action_id=f"ACT-{uuid.uuid4().hex[:8].upper()}",
            session_id=session.session_id,
            customer_id=session.customer_id,
            tool=tool.name,
            arguments=args,
            reason=reason,
        )
        with self.store.lock:
            self.store.actions[action.action_id] = action
        tracer.event("approval_requested", step, action_id=action.action_id, tool=tool.name, arguments=args, reason=reason)
        return action

    @staticmethod
    def _approval_reply(action: PendingAction) -> str:
        if action.tool == "issue_refund":
            return (
                f"Your refund request of ${action.arguments['amount']:.2f} for order {action.arguments['order_id']} "
                f"needs a quick review by our team (reference {action.action_id}). I'll confirm here once it's approved."
            )
        return f"That request needs a quick review by our team (reference {action.action_id})."

    @staticmethod
    def _final_json(text: str) -> str:
        return json.dumps({"action": "final_answer", "rationale": "", "answer": text})

    def _finish(
        self, session: Session, tracer: Tracer, t0: float, reply: str, status: str, steps: int,
        pending: dict[str, Any] | None = None, security: list[str] | None = None,
    ) -> TurnResult:
        latency = (time.perf_counter() - t0) * 1000
        tracer.event("final_answer", answer=reply, status=status, steps=steps, latency_ms=round(latency, 2))
        return TurnResult(
            session_id=session.session_id, turn=tracer.turn, reply=reply, status=status, steps=steps,
            latency_ms=round(latency, 2), pending_action=pending, security_events=list(security or []),
        )
