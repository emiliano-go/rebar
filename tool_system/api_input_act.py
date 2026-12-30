"""Let the input head answer record requests (REBAR_INPUT_ACT=1, off until it passes its exam).

Messages it reads as unrelated to the records go on to the rest of the pipeline untouched.
"""
from __future__ import annotations

import functools
import os
from typing import Any

from api_input_shadow import loaded
from api_text import extract_user_text
from organ.graph import act, understand

_PENDING: dict[tuple[str, str], act.Pending] = {}


ACTIONS = {"change": understand.CHANGES, "ask": ("query", "total")}     # what a message of that kind can want


def enabled() -> bool:
    return os.environ.get("REBAR_INPUT_ACT", "0").strip() == "1"


@functools.lru_cache(maxsize=512)
def _named(earlier: str) -> tuple[tuple[str, str], ...]:
    """(store, name) of what an earlier message named. Read once, not on every later turn."""
    model, tools = loaded()
    return tuple((got.tool, name) for got in understand.understand_all(model, earlier, tools)
                 if got.tool != understand.NONE and (name := got.values.get("title") or got.values.get("item")))


def handle(messages: list[dict[str, Any]], ctl: Any, user: str, chat: str,
           trace: Any, answer_only: bool = False, kind: str = "", sure: float = 0.0) -> dict[str, str] | None:
    """`answer_only`: take just the yes or no to something this head asked about."""
    users = [extract_user_text([m]) or "" for m in messages if m.get("role") == "user"]
    text, key = users[-1], (user, chat)
    waiting = _PENDING.pop(key, None)
    if waiting is not None:
        agreed = act.answer_to(text)
        if agreed is not None:
            reply = act.apply(ctl, waiting) if agreed else None
            trace.decision("input_head", "confirm", "apply" if agreed else "drop")
            return {"text": reply.text if reply else act.voice.say(None, "act.dropped"),
                    "status": "applied" if agreed else "declined"}
    if answer_only:
        if waiting is not None:  # not an answer: it is read as a request further on
            _PENDING[key] = waiting
        return None
    model, tools = loaded()
    by_name = {t.name: t for t in tools}
    recent = []  # what this chat named before, so "it" has something to point at
    for earlier in users[-5:-1]:
        recent += _named(earlier)
    held: dict[str, list] = {}      # each store read once a turn, and only if it is asked about

    def holds(tool, part):
        if tool.name not in held:
            held[tool.name] = ctl._read(tool.name) or []
        return bool(act.named_in(held[tool.name], tool, part))
    actions = ACTIONS.get(kind)
    requests = understand.understand_all(model, text, tools, recent, actions=actions, holds=holds if actions else None)
    if requests[0].tool == understand.NONE:
        return None
    replies, statuses = [], []
    for request in requests:
        if request.tool == understand.NONE:
            continue
        reply = act.act(ctl, request, by_name[request.tool], save=kind == "change" and sure >= understand.UNSURE)
        trace.decision("input_head", "act", f"{request.tool}.{request.action}",
                       reason=reply.status, scores={"sure": round(request.sure, 2)})
        replies.append(reply.text)
        # not understood here: the other organs get the words before the user is asked again
        statuses.append("missing" if actions and (request.ask or reply.status == "unsure") else reply.status)
        if reply.pending is not None:  # one change at a time waits for a yes
            _PENDING[key] = reply.pending
            break
    return {"text": "\n\n".join(replies), **_outcome(statuses)}


def _outcome(statuses: list[str]) -> dict[str, Any]:
    """One status for what was said to each request. Only reads can end "missing" (act.act)."""
    if "confirm" in statuses:
        return {"status": "confirm"}
    if "ask" in statuses:
        return {"status": "ask"}
    if "done" in statuses:
        return {"status": "act"}
    return {"status": "missing", "read_miss": True}


def snapshot(user: str):
    """What is waiting on this user now; the returned call puts it back."""
    held = {k: v for k, v in _PENDING.items() if k[0] == user}

    def restore() -> None:
        drop(user)
        _PENDING.update(held)
    return restore


def drop(user: str) -> None:
    for key in [k for k in _PENDING if k[0] == user]:
        del _PENDING[key]
