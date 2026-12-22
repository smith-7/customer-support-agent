"""Structured, redacted trace events for observability.

Every event is redacted at write time, so PII never reaches the trace store or
the /trace endpoint, and is mirrored to the Python logger (which also has a
redacting filter).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.guardrails.redaction import redact
from app.storage.repository import Session

logger = logging.getLogger("agent.trace")


class Tracer:
    def __init__(self, session: Session, turn: int):
        self.session = session
        self.turn = turn

    def event(self, type_: str, step: int | None = None, duration_ms: float | None = None, **data: Any) -> None:
        evt: dict[str, Any] = {"ts": round(time.time(), 3), "turn": self.turn, "type": type_}
        if step is not None:
            evt["step"] = step
        if duration_ms is not None:
            evt["duration_ms"] = round(duration_ms, 2)
        evt["data"] = redact(data)
        self.session.trace.append(evt)
        logger.info("%s", json.dumps(evt, default=str))


class Timer:
    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000
