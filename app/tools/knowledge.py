"""search_kb: keyword search over help-center articles.

Simple token-overlap scoring is enough for a handful of articles and needs no
model download. The RAG option of this exercise is where retrieval quality
would get real attention.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import Tool, ToolContext

STOPWORDS = {"the", "a", "an", "is", "are", "what", "your", "my", "how", "do", "i", "of", "to", "for", "on", "can", "you", "me", "it", "in", "and"}


def _tokens(text: str) -> set[str]:
    words = {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower())}
    return words - STOPWORDS


class SearchKbArgs(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=2, ge=1, le=5)


def search_kb(ctx: ToolContext, args: SearchKbArgs) -> dict[str, Any]:
    q = _tokens(args.query)
    scored = []
    for doc in ctx.repo.kb:
        score = len(q & _tokens(doc["title"])) * 2 + len(q & _tokens(doc["content"]))
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda s: s[0], reverse=True)
    return {"results": [dict(d) for _, d in scored[: args.top_k]]}


TOOL = Tool(
    name="search_kb",
    description="Search help-center articles about policies, shipping, returns and warranty.",
    args_model=SearchKbArgs,
    handler=search_kb,
)
