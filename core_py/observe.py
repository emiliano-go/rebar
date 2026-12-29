"""The one place the loop reports what it is doing, at the level REBAR_OBSERVE asks for.

    off     nothing
    error   an organ that crashed
    info    (default) one line per turn: how it ended, how long, which organs ran
    debug   every organ run and stop: try, outcome, time, what the judge said as codes
    trace   debug, plus the text involved: requests, replies, searches and sentences shown.
            It writes what users typed and what was read into the server's log: switch it on to
            debug, not to leave on.

Lines go to stderr as `rebar <level> <event> key=value ...`. Below trace no text from a user, a
page or a file is printed. This is separate from the turn graph (turn_graphs.jsonl), which is the
record of every turn and is written at every level.
"""
from __future__ import annotations

import contextvars
import json
import os
import sys

LEVELS = ("off", "error", "info", "debug", "trace")
ENV = "REBAR_OBSERVE"
_TURN: contextvars.ContextVar[str] = contextvars.ContextVar("rebar_turn", default="")


def enabled(level: str) -> bool:
    asked = os.environ.get(ENV) or "info"
    if asked not in LEVELS:
        raise ValueError("%s=%r: use one of %s" % (ENV, asked, ", ".join(LEVELS)))
    return LEVELS.index(level) <= LEVELS.index(asked)


def turn(turn_id: str) -> None:
    """Name the turn that the lines from here on belong to."""
    _TURN.set(turn_id)


def _shown(value) -> str:
    if isinstance(value, str) and value and " " not in value and "\n" not in value:
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def emit(level: str, event: str, text: dict | None = None, **fields) -> None:
    """One line. `text` holds anything a person wrote or read: printed at trace only, with
    secrets removed and long values cut."""
    if not enabled(level):
        return
    if text and enabled("trace"):
        from organ.graph.trace import _scrub

        fields.update(_scrub(text))
    if _TURN.get():
        fields = {"turn": _TURN.get(), **fields}
    print(" ".join(["rebar", level, event] + ["%s=%s" % (k, _shown(v)) for k, v in fields.items()
                                              if v not in (None, "", [])]),
          file=sys.stderr, flush=True)
