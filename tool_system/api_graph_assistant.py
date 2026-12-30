"""Questions about the assistant, answered before the record gates (REBAR_GRAPH_ASSISTANT=0 turns it off)."""
from __future__ import annotations

import os
from typing import Any

from api_text import extract_user_text
from core_py import voice_lines
from organ.graph import assistant_turn
from organ.graph.trace import NULL_TURN


def enabled() -> bool:
    return os.environ.get("REBAR_GRAPH_ASSISTANT", "1").strip() != "0"


def handle(messages: list[dict[str, Any]], trace: Any = None, kind: str = "") -> dict[str, str] | None:
    """Set the reply language for this turn and answer it when it is about the assistant."""
    trace = trace or NULL_TURN
    users = [extract_user_text([m]) or "" for m in messages if m.get("role") == "user"]
    if not users:
        return None
    voice_lines.set_language(assistant_turn.reply_language(users))
    got = assistant_turn.answer(users[-1], users[:-1],
                                detect=(lambda t: assistant_turn.clock(t) if t == users[-1] else assistant_turn.classify(t))
                                if kind == "clock" else assistant_turn.classify,
                                name=os.environ.get("REBAR_NAME", "Rebar"),
                                said=next((m["content"] for m in reversed(messages) if m.get("role") == "assistant"
                                           and isinstance(m.get("content"), str)), ""))
    trace.decision("api_graph_assistant", "gate", "handle" if got else "skip",
                   candidates=["handle", "skip"], reason=got[0] if got else "not about me")
    return {"text": got[1], "status": got[0]} if got else None
