"""What every move sees of the turn, and how a handler's reply becomes an observation."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from organ.graph.big_loop import Obs
from organ.graph.memory_turn import statement_of

# What an organ or the engine calls its outcome. Anything not listed is never taken as done.
_STATUS = {"done": "done", "smalltalk": "done", "applied": "done", "preview": "done", "active": "done",
           "ongoing": "done", "code_status": "done", "extracted": "done", "declined": "done",
           "rolled_back": "done", "act": "done",
           "call": "ambiguous",          # a client tool call: waiting for its result
           "missing": "missing", "unresolved": "missing",
           "ambiguous": "ambiguous", "clarify": "ambiguous", "ask": "ambiguous", "confirm": "ambiguous",
           "pending": "ambiguous", "pending_confirm": "ambiguous", "plan_repair": "ambiguous",
           "conflict": "ambiguous"}


def status_of(said: Any) -> str:
    return "done" if said is None else _STATUS.get(str(said), "failed")


def said(reply: dict | None, label: str, key: str = "text") -> Obs | None:
    """A handler's reply as an observation; None when the handler passed."""
    if reply is None:
        return None
    status = status_of(reply.get("status"))
    return Obs(status, str(reply.get(key) or ""), data={
        "tool_calls": reply.get("tool_calls"),
        "trace": "%s: %s" % (label, reply.get("status")),
        "result": reply})


class Turn:
    """One chat turn as the moves see it."""

    def __init__(self, req: dict[str, Any], ctl: Any, user: str, trace: Any,
                 engine: Callable[[list], dict] | None) -> None:
        from api_text import extract_user_images, extract_user_text

        self.req, self.ctl, self.user, self.trace, self.engine = req, ctl, user, trace, engine
        self.original = req.get("messages") or [{}]
        raw_asked = extract_user_text(self.original)
        self.raw_asked = raw_asked
        self.asked = (ctl._strip_polite_wrapper(raw_asked)
                      if hasattr(ctl, "_strip_polite_wrapper") else raw_asked)
        self.images = extract_user_images(self.original)
        self.from_user = self.original[-1].get("role") == "user"
        # a picture or a tool result coming back is not a plain message
        self.plain = self.from_user and not self.images
        self.chat = str(extract_user_text(self.original[:2]))[:80]

    def messages(self, part: str) -> list[dict]:
        if part == self.asked and part == self.raw_asked:
            return self.original
        return [*self.original[:-1], {"role": "user", "content": part}]

    def before(self, part: str) -> str | None:
        return next((str(m.get("content")) for m in reversed(self.original[:-1]) if m.get("role") == "assistant"), None)

    def may_say(self, part: str) -> bool:
        # only a plain question is sure to change nothing; the parts of one lose their "?"
        return statement_of(part) is not None or not self.asked.rstrip().endswith("?")
