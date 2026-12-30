"""Serve meetings, reminders and schedule questions over the graph.

Writes go through the owner's existing paths, never a raw archive save:
a meeting is one `do_create` on the meetings record tool (its policy, journal and undo), and
a reminder is the engine's own standing-job request followed by its own confirm. Reads use
the controller's visible-rows load. Times use REBAR_TZ (an IANA name) or the host's zone.
"""
from __future__ import annotations

import conversation_state
import json
import re
import os
import threading
import uuid
from datetime import datetime, tzinfo
from typing import Any, Optional
from zoneinfo import ZoneInfo

from organ.graph.schedule_turn import ScheduleTurn
from organ.graph.trace import NULL_TURN
sched = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal', 'schedule')

_LOCK = threading.Lock()
_IN_TURN = threading.local()                # set while this thread is inside a schedule turn
_USERS: dict[str, ScheduleTurn] = {}       # by person and chat
QUESTION_TOOL = "ask_user_question"


def _zone() -> tzinfo:
    name = os.environ.get("REBAR_TZ", "").strip()
    if name:
        return ZoneInfo(name)
    local = datetime.now().astimezone().tzinfo
    if local is None:
        raise RuntimeError("the host has no local timezone; set REBAR_TZ")
    return local


_MEETING_FIELDS = ("title", "date", "time", "who", "location")


def reminder_sentence(record: dict[str, Any], tz: tzinfo) -> str:
    """The engine's own sentence for a reminder schedule, in its canonical forms."""
    schedule = record["schedule"]
    note = str(record["note"])
    if schedule["kind"] == "once":
        moment = datetime.fromtimestamp(float(schedule["ts"]), tz)
        return f"remind me to {note} on {moment:%Y-%m-%d} at {moment:%H:%M}"
    clock = f"{int(schedule['hh']):02d}:{int(schedule['mm']):02d}"
    if schedule["kind"] == "daily":
        return f"remind me to {note} daily at {clock}"
    if schedule["kind"] == "weekdays":
        return f"remind me to {note} weekdays at {clock}"
    raise sched.ScheduleError("unsupported_recurrence")


class ControllerStore:
    """The archives of one user, read through the controller and written through its paths."""

    def __init__(self, ctl: Any, tz: tzinfo) -> None:
        self._ctl = ctl
        self._tz = tz

    def load(self, archive: str) -> list[dict[str, Any]]:
        return list(self._ctl._load(archive) or [])

    def create(self, archive: str, record: dict[str, Any]) -> dict[str, Any]:
        if archive == sched.MEETINGS:
            fields = {k: record[k] for k in _MEETING_FIELDS if record.get(k)}
            stored = self._ctl.do_create(archive, fields)
            if not isinstance(stored, dict) or not stored.get("id"):
                raise sched.ScheduleError("engine_refused")
            return stored
        if archive == sched.JOBS:
            # the engine asks for the standing job and holds it until its own confirm
            asked = self._ctl.turn(reminder_sentence(record, self._tz))
            if (asked or {}).get("status") != "pending_confirm":
                raise sched.ScheduleError("engine_refused")
            done = self._ctl.turn("confirm")
            if (done or {}).get("status") != "done":
                raise sched.ScheduleError("engine_refused")
            return dict(record, id=str(done.get("id") or ""))
        raise sched.ScheduleError("unknown_archive")

    def remove(self, archive: str, row: dict[str, Any]) -> None:
        """Delete one stored item through its owner's own path. The caller has the user's yes;
        a refusal from the owner is raised, never reported as done.

        A meeting is a record: its row goes through the record store's delete. A reminder is a
        standing job: the jobs tool cancels it (its own pending cancel and confirm), because a
        raw row delete would leave the job firing.
        """
        if archive == sched.MEETINGS:
            if not self._ctl.do_delete(archive, row):
                raise sched.ScheduleError("engine_refused")
            return
        if archive == sched.JOBS:
            asked = self._ctl.turn(f"cancel reminder {row.get('id', '')}")
            if (asked or {}).get("status") != "pending_confirm":
                raise sched.ScheduleError("engine_refused")
            done = self._ctl.turn("confirm")
            if (done or {}).get("status") != "done":
                raise sched.ScheduleError("engine_refused")
            return
        raise sched.ScheduleError("unknown_archive")


_CALENDAR_ARCHIVES = ("meetings.json", "meetings")
#: Function words and the schedule's own vocabulary: never evidence of another record kind.
_NOT_A_KIND = frozenset("""
a an the of and or to for on in at by with from off that this it its is are was be do does did
have has had what whats what's when where which who how i me my we our you your am can will
keep mind name sign up no yes so if then than too also just all any some one new
schedule schedules scheduled agenda calendar meeting meetings appointment appointments event
events remind reminder reminders today tomorrow tonight day days week weekend morning afternoon
evening night monday tuesday wednesday thursday friday saturday sunday coming upcoming busy free
planned anything book booked
""".split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).casefold()))


def other_domain_words(registry: dict[str, Any]) -> frozenset[str]:
    """Words that name a record kind other than the calendar, from the tool registry.

    Each non-calendar tool contributes the words of its keywords and declared nouns (a verb
    such as "spent" is a keyword of the expenses tool). Words the calendar tool also owns
    ("lunch", "call") and the schedule's own vocabulary are left out, so a calendar question
    keeps its calendar reading.
    """
    calendar: set[str] = set(_NOT_A_KIND)
    other: set[str] = set()
    for tool in (registry or {}).get("tools") or []:
        if not isinstance(tool, dict):
            continue
        nouns = tool.get("nouns") or {}
        words: set[str] = set()
        for entry in list(tool.get("keywords") or []) + list(nouns.get("specific") or []) \
                + list(nouns.get("generic") or []):
            words |= _words(entry)
        if tool.get("archive") in _CALENDAR_ARCHIVES or tool.get("name") == "meetings":
            calendar |= words
        else:
            other |= words
    return frozenset(other - calendar)


def offers_question(req: dict[str, Any]) -> bool:
    """Whether the request declares the user-question tool, so a card can be shown."""
    for tool in req.get("tools") or []:
        if isinstance(tool, dict) and (tool.get("function") or {}).get("name") == QUESTION_TOOL:
            return True
    return False


def _question_call(question: dict[str, Any]) -> dict[str, Any]:
    option = [{"label": label, "description": ""} for label in question["options"]]
    entry: dict[str, Any] = {"id": "answer", "question": question["question"],
                             "header": "Schedule"}
    if option:
        entry["options"] = option
    arguments = json.dumps({"questions": [entry]}, ensure_ascii=False)
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": QUESTION_TOOL, "arguments": arguments}}


def _turn_for(user: str, tz: tzinfo) -> ScheduleTurn:
    if user not in _USERS:
        _USERS[user] = ScheduleTurn(store=None, clock=lambda: datetime.now(tz), tz=tz)
        conversation_state.bounded(_USERS)
    return _USERS[user]


def handle(text: str, ctl: Any, user: str, offers: bool,
           trace: Any = None) -> Optional[dict[str, Any]]:  # trace: TurnTrace | None
    """The reply for a schedule turn, or None when the message is not a schedule turn.

    The reply has `content`, `status` and `tool_calls` (a question card when the request
    declares the question tool and the reply asks something), in the chat wire shape.
    """
    trace = trace or NULL_TURN
    if not text.strip():
        trace.decision("api_graph_schedule", "gate", "skip", candidates=["handle", "skip"],
                       reason="disabled or empty message")
        return None
    if getattr(_IN_TURN, "active", False):
        # The engine, asked from inside this turn (a standing job or a cancel), sent its sentence back
        # here. Answering it would re-enter the same turn and the lock: refuse it loudly instead.
        raise sched.ScheduleError("engine_reentered")
    with _LOCK:
        _IN_TURN.active = True
        try:
            tz = _zone()
            turn = _turn_for(user, tz)
            turn.store = ControllerStore(ctl, tz)
            turn.other_domain = other_domain_words(getattr(ctl, "registry", None) or {})
            reply = turn.handle(text, trace=trace)
        finally:
            _IN_TURN.active = False
    if reply is None:
        trace.decision("api_graph_schedule", "gate", "skip", candidates=["handle", "skip"],
                       reason="schedule turn declined the message")
        return None
    trace.decision("api_graph_schedule", "gate", "handle", candidates=["handle", "skip"],
                   reason=f"schedule turn answered ({reply['status']})")
    calls = None
    content = reply["text"]
    question = reply.get("question")
    if question is not None and offers:
        calls = [_question_call(question)]
        content = ""
    return {"content": content, "status": reply["status"], "sources": reply["sources"],
            "tool_calls": calls}


def _turns(user: str) -> list:
    return [_USERS[user]] if user in _USERS else []


def snapshot(user: str):
    """What each organ turn of this user holds now; the returned call puts it back."""
    held = [(turn, dict(vars(turn))) for turn in _turns(user)]

    def restore() -> None:
        for turn, was in held:
            turn.__dict__.clear()
            turn.__dict__.update(was)
    return restore


def drop(user: str) -> None:
    if user in _USERS:
        _USERS[user].pending = None
