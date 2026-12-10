"""Decision-trace rendering for the API: compose, format, present.

Split out of rebar_api.py; LAST_TRACE is imported back there so the
turn pipeline and the renderer share the one list object.
"""
import json
import os
import re
import sys
import threading
import time


class _LastTrace(threading.local):
    """The trace of the call running on this thread.

    It was one dict shared by every request, so two replies racing each other
    overwrote one another and a turn could carry the events of the request that
    named its session. The mapping shape is kept because the rest of the file
    reads it that way; only the scope changes.
    """

    def __init__(self):
        self._events = []

    def get(self, key, default=None):
        return self._events if key == "events" else default

    def __getitem__(self, key):
        if key != "events":
            raise KeyError(key)
        return self._events

    def __setitem__(self, key, value):
        if key == "events":
            self._events = value


LAST_TRACE = _LastTrace()



def compose_trace(text, r, routed=None, route_ms=None):
    """The reasoning path of one handle() call, as event dicts.

    A plain turn used to explain itself in two lines, because only the repair
    path appended events. The router's own verdict is the first decision the
    pipeline makes and the cheapest to state truthfully, so it leads - and it
    is stated even when it matched nothing, because "no record tool matched,
    so this went to the fallback" is the interesting half of a plain turn.
    """
    ev = [{"step": "you", "text": text}]
    ev.append({"step": "route",
               "verdict": routed or "no record tool matched",
               "ms": route_ms})
    if not isinstance(r, dict):
        return ev
    # the repair path first (refusal -> proposal -> gates -> replay),
    # the final doorman verdict last - the trace reads like it happened
    for e in r.get("fallback_trace") or []:
        ev.append(e)
    d = {"step": "doorman", "verdict": r.get("status")}
    for k in ("tool", "action", "reason", "detail"):
        if r.get(k) is not None:
            d[k] = r.get(k)
    if r.get("status") == "pending_confirm":
        d["note"] = "mutation gated - waiting for your confirm"
    if r.get("proposed_by"):
        d["note"] = ("the repaired phrasing passed all gates - this is "
                     "the outcome")
    ev.append(d)
    return ev



def format_event_line(i, e):
    """One trace event rendered as its numbered readable line - shared by
    format_trace() and the live streaming emitter, so a streamed turn's
    accumulated reasoning is byte-identical to the non-stream payload."""
    step = e.get("step", "?")
    if step == "you":
        return '%d. you said: "%s"' % (i, e.get("text", ""))
    if step == "doorman":
        bits = [str(e.get("verdict"))]
        for k in ("tool", "action", "reason"):
            if e.get(k):
                bits.append("%s %s" % (k, e[k]))
        if e.get("detail"):
            bits.append("- %s" % e["detail"])
        if e.get("note"):
            bits.append("(%s)" % e["note"])
        if e.get("ms") is not None:
            bits.append("%dms" % e["ms"])
        return "%d. doorman: %s" % (i, " - ".join(bits))
    v = str(e.get("verdict", ""))
    if e.get("proposal"):
        v = '%s - "%s"' % (v, e["proposal"])
    if e.get("ms") is not None:
        v = "%s - %dms" % (v, e["ms"])
    return "%d. %s: %s" % (i, step, v)



def format_trace():
    """The last decision's path, rendered for the chat."""
    evs = LAST_TRACE.get("events") or []
    if not evs:
        return ("Nothing to explain yet - ask me something first.")
    lines = ["How I decided your last message:", ""]
    for i, e in enumerate(evs, 1):
        lines.append(format_event_line(i, e))
    lines.append("")
    lines.append("(the thinking is a fixed pipeline - route, abstain, "
                  "repair, gates - every step above is replayable and "
                  "none of it is hidden)")
    return "\n".join(lines)


class _LiveTrace(list):
    """A trace list that also notifies an observer per appended event, so
    the API can stream the decision live while the pipeline runs instead
    of showing a bare "thinking" placeholder. The observer failure is
    never fatal: the trace itself is the source of truth."""

    def __init__(self, on_event=None):
        super().__init__()
        self.on_event = on_event

    def append(self, ev):
        super().append(ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:
                pass

