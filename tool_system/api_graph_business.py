"""Business questions and multi-row actions on the chat path. REBAR_GRAPH_BUSINESS=0 turns
it off."""
from __future__ import annotations

import datetime
import os
import re

import conversation_state
from core_py.shared import pure_confirm, pure_decline
from core_py.voice_lines import say
business = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal', 'business')

_WAITING: dict[str, business.Plan] = {}  # person and chat -> the change that asked for a yes
_NO = re.compile(r"\s*(?:nope|cancel|stop|don't)[.!]?\s*$", re.IGNORECASE)


def enabled() -> bool:
    return os.environ.get("REBAR_GRAPH_BUSINESS", "1").strip() != "0"


def handle(text: str, user: str, ctl, said: str | None = None) -> dict | None:
    """`user` names the person and the chat; `ctl` is the record controller; `said` is the reply just above this message
    when the client sends the conversation. Called on every plain turn, so any other message
    drops a waiting plan."""
    if plan := _WAITING.pop(user, None):
        if pure_confirm(text) and (said is None or plan.intro in said):
            return {"text": business.carry_out(plan, ctl.turn), "status": "done"}
        if _NO.match(text) or pure_decline(text):
            return {"text": say(None, "biz.cancelled"), "status": "done"}
        # anything else drops the plan: a later "yes" must not run it
    got = business.answer(text, ctl._read, datetime.datetime.now().astimezone().date())
    if got is None:
        return None
    if isinstance(got, business.Plan):
        _WAITING[user] = got
        conversation_state.bounded(_WAITING)
        return {"text": got.intro, "status": "pending_confirm"}
    return {"text": got, "status": "done"}


def snapshot(user: str):
    """What is waiting on this user now; the returned call puts it back."""
    held = _WAITING.get(user)

    def restore() -> None:
        drop(user)
        if held is not None:
            _WAITING[user] = held
    return restore


def drop(user: str) -> None:
    _WAITING.pop(user, None)
