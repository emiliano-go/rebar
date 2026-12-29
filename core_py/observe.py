"""The one place rebar reports what it is doing. Standard library only: everything imports it.

    REBAR_OBSERVE      a level, then optional per-part levels: "info", "info,web=trace,mt=debug"
    REBAR_OBSERVE_DIR  a directory for the files; unset, nothing is written to disk

    off     nothing (a fallback still speaks: it must never be silent)
    error   an organ that crashed
    info    (default) one line per turn: how it ended, how long, which organs ran
    debug   every organ run and stop: try, outcome, time, what the judge said as codes
    trace   debug, plus the text involved: requests, replies, searches, sentences, and the
            per-part records below. It writes what users typed and what was read: switch it on to
            debug, not to leave on.

The call tracer records every function call, so it is never part of a general level: ask for it
by name, "info,calls=trace".

Lines go to stderr as `rebar <level> <event> key=value ...`; files are
REBAR_OBSERVE_DIR/<name>.jsonl, private to the owner, never followed through a link, and bounded.
Below trace no text from a user, a page or a file is printed or written. The turn graph
(turn_graphs.jsonl) is not part of this: it is the record of every turn and is always written.
"""
from __future__ import annotations

import contextvars
import json
import os
import stat
import sys

from core_py.scrub import scrub

LEVELS = ("off", "error", "info", "debug", "trace")
PARTS = ("loop", "web", "docs", "graph", "plan", "verify", "consumer", "mt", "mcp", "code", "calls")
ENV, DIR_ENV = "REBAR_OBSERVE", "REBAR_OBSERVE_DIR"
MAX_FILE = 64 * 1024 * 1024
# switches this replaced: a setup that still sets one must hear about it, not trace nothing
RETIRED = {
    "REBAR_" + name: instead for name, instead in (
        ("GRAPH_TRACE_DIR", "graph=trace"), ("GRAPH_TRACE_CALLS", "calls=trace"),
        ("WEB_TRACE", "web=debug"), ("LOOP_LOG", "docs=trace"), ("CHAIN_DEBUG", "consumer=trace"),
        ("COMPONENT_TRACE", "consumer=trace"), ("COVERAGE_TRACE", "consumer=trace"),
        ("PREF_DEBUG", "consumer=trace"), ("MULTIHOP_TRACE", "consumer=debug"),
        ("MULTIVIEW_TRACE", "consumer=trace"), ("ABSTAIN_ORGAN_DEBUG", "consumer=trace"),
        ("PLAN_TRACE", "plan=trace"), ("STEP_CONTROLLER_TRACE", "plan=trace"),
        ("VERIFIER_TRACE", "verify=trace"), ("MT_CONTROLLER_LOG", "mt=debug"),
        ("MT_MISSING_ARG_LOG", "mt=debug"), ("MT_DRY_RUN_LOG", "mt=debug"),
        ("MT_VERIFY_DECODE_LOG", "mt=debug"), ("MT_DEBUG_EP", "mt=trace"),
        ("DEBUG_IRREL", "mt=trace"), ("MCP_TRACE", "mcp=debug"), ("MCP_TRACE_PATH", "mcp=debug"),
        ("VERBOSE_LOG", "trace"), ("FALLBACK_LOG", "error"))
}

_TURN: contextvars.ContextVar[str] = contextvars.ContextVar("rebar_turn", default="")
_parsed: tuple[str, int, dict] | None = None


def _levels() -> tuple[int, dict]:
    global _parsed
    asked = os.environ.get(ENV) or "info"
    if _parsed is None or _parsed[0] != asked:
        general, parts = "info", {}
        for piece in filter(None, (p.strip() for p in asked.split(","))):
            part, _, level = piece.rpartition("=")
            if level not in LEVELS or (part and part not in PARTS):
                raise ValueError("%s=%r: a level is one of %s, a part one of %s"
                                 % (ENV, asked, ", ".join(LEVELS), ", ".join(PARTS)))
            if part:
                parts[part] = LEVELS.index(level)
            else:
                general = level
        _parsed = (asked, LEVELS.index(general), parts)
    return _parsed[1], _parsed[2]


def check() -> None:
    """At start: the setting parses and nothing sets a switch that no longer does anything."""
    _levels()
    old = sorted(name for name in RETIRED if os.environ.get(name))
    if old:
        raise ValueError("no longer read, use %s with %s: %s" % (
            ENV, DIR_ENV, "; ".join("%s is now %s" % (n, RETIRED[n]) for n in old)))


def enabled(level: str, part: str = "loop") -> bool:
    general, parts = _levels()
    if part == "calls":         # only when asked for by name
        general = 0
    return LEVELS.index(level) <= parts.get(part, general)


def directory() -> str:
    return os.environ.get(DIR_ENV) or ""


def turn(turn_id: str):
    """Name the turn that the lines from here on belong to; pass the result to `done`."""
    return _TURN.set(turn_id)


def done(token) -> None:
    _TURN.reset(token)


def current_turn() -> str:
    return _TURN.get()


def _shown(value) -> str:
    if isinstance(value, str) and value and " " not in value and "\n" not in value:
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def emit(level: str, event: str, text: dict | None = None, part: str = "loop", **fields) -> None:
    """One line. `text` holds anything a person wrote or read: printed at trace only, with
    secrets removed and long values cut."""
    if not enabled(level, part):
        return
    if text and enabled("trace", part):
        fields.update(scrub(text))
    if _TURN.get():
        fields = {"turn": _TURN.get(), **fields}
    say(" ".join(["rebar", level, event] + ["%s=%s" % (k, _shown(v)) for k, v in fields.items()
                                            if v not in (None, "", [])]))


def say(*lines: str) -> None:
    """To stderr. A closed or full stderr loses the line, never the turn."""
    try:
        print(*lines, sep="\n", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def append(name: str, line: str, limit: int = MAX_FILE) -> None:
    """One line onto REBAR_OBSERVE_DIR/<name>. A full file takes no more; a link or anything
    that is not a plain file is refused."""
    data = (line + "\n").encode("utf-8", "replace")
    os.makedirs(directory(), mode=0o700, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK | os.O_NOFOLLOW
    fd = os.open(os.path.join(directory(), name), flags, 0o600)
    try:
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode) and info.st_size + len(data) <= limit:
            os.write(fd, data)
    finally:
        os.close(fd)


def record(name: str, row: dict, part: str, level: str = "trace") -> None:
    """One diagnostic row in <name>.jsonl. Rows that may hold text are written at trace (the
    default); pass level="debug" only for rows made of numbers, names and codes. A row that
    cannot be written is said at error level and never changes an answer."""
    if not directory() or not enabled(level, part):
        return
    try:
        if _TURN.get():
            row = {"turn": _TURN.get(), **row}
        append(name + ".jsonl", json.dumps(row, ensure_ascii=False, default=str))
    except (OSError, TypeError, ValueError) as exc:
        emit("error", "record-failed", part=part, name=name, error=type(exc).__name__)
