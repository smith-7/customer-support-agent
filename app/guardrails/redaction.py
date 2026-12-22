"""PII redaction for anything we log or expose in traces.

Two layers:
1. Key-based: values under known PII keys (email, phone, ...) are masked.
2. Pattern-based: emails, card numbers and phone numbers in free text.

Order ids, money amounts and dates are deliberately left alone, because the
trace is useless for debugging without them.
"""

from __future__ import annotations

import logging
import re
from typing import Any

PII_KEYS = {"email", "phone", "address", "card_number", "ssn", "dob"}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# 13-19 digits, optionally grouped by spaces or dashes (no dots, so amounts/timestamps don't match).
CARD_RE = re.compile(r"(?<![\w.])(?:\d[ -]?){12,18}\d(?![\w]|\.\d)")
# North-American style and international numbers: [+cc] [(]area[)] 3 digits 4 digits.
PHONE_RE = re.compile(r"(?<![\w.])\+?(?:\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d|\.\d)")


def redact_text(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = CARD_RE.sub("[REDACTED_CARD]", text)
    return PHONE_RE.sub("[REDACTED_PHONE]", text)


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k.lower() in PII_KEYS and v else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


class RedactingFilter(logging.Filter):
    """Attach to log handlers so application logs never contain raw PII."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_text(str(record.msg))
        if record.args:
            record.args = tuple(redact(a) if isinstance(a, (str, dict, list)) else a for a in record.args)
        return True
