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


# refusals that only say this organ could not use these words. The screens ("unsupported"), access
# and anything pending are answers, and stay final
NOT_MINE = ("no_action", "no_value", "no_subject", "nonexistent", "no_record", "no_field",
            "unsupported_field", "no_tool")


def release(obs: Obs) -> Obs:
    """A refusal of the words leaves the request to the other moves."""
    raw = obs.data.get("result")
    if not (isinstance(raw, dict) and raw.get("status") == "abstain" and raw.get("reason") in NOT_MINE and not raw.get("own_file")):
        return obs
    return Obs("missing", obs.text, obs.value, {**obs.data, "released": True})


def status_of(said: Any) -> str:
    return "done" if said is None else _STATUS.get(str(said), "failed")


def said(reply: dict | None, label: str, key: str = "text") -> Obs | None:
    """A handler's reply as an observation; None when the handler passed."""
    if reply is None:
        return None
    status = status_of(reply.get("status"))
    return Obs(status, str(reply.get(key) or ""), data={
        **({"read_miss": True} if reply.get("read_miss") else {}),
        "tool_calls": reply.get("tool_calls"),
        "trace": "%s: %s" % (label, reply.get("status")),
        "result": reply})


LOOK_BACK = 8       # user messages a picture stays in view for


class Turn:
    """One chat turn as the moves see it."""

    def __init__(self, req: dict[str, Any], ctl: Any, user: str, trace: Any) -> None:
        import conversation_state
        from api_text import extract_user_images, extract_user_text

        self.req, self.ctl, self.user, self.trace = req, ctl, user, trace
        self.original = req.get("messages") or [{}]
        raw_asked = extract_user_text(self.original)
        self.raw_asked = raw_asked
        self.asked = ctl._strip_polite_wrapper(raw_asked)
        self.files, self.refused = req.get("files") or [], req.get("files_refused") or []
        self.images = extract_user_images(self.original)
        # a picture shown earlier in this chat can still be asked about
        self.shown = self.images or next((got for at in range(len(self.original) - 1, max(-1, len(self.original) - 1 - 2 * LOOK_BACK), -1)
                                          if self.original[at].get("role") == "user"
                                          and (got := extract_user_images([self.original[at]]))), [])
        self.from_user = self.original[-1].get("role") == "user"
        # a picture or a tool result coming back is not a plain message
        self.plain = self.from_user and not self.images
        self.chat = conversation_state.name(ctl)       # given once, where the turn comes in
        self.talk = conversation_state.slot(user, self.chat)

    def messages(self, part: str) -> list[dict]:
        if part == self.asked and part == self.raw_asked:
            return self.original
        return [*self.original[:-1], {"role": "user", "content": part}]

    def before(self, part: str) -> str | None:
        return next((str(m.get("content")) for m in reversed(self.original[:-1]) if m.get("role") == "assistant"), None)

    def may_say(self, part: str) -> bool:
        # only a plain question is sure to change nothing; the parts of one lose their "?"
        return statement_of(part) is not None or not self.asked.rstrip().endswith("?")
