"""Log every call of this project's functions: name, arguments, result, time, and errors.

On with REBAR_GRAPH_TRACE_CALLS=1 and REBAR_GRAPH_TRACE_DIR set. One file per process and day,
``calls-YYYY-MM-DD-<pid>.jsonl``: a "call" line when a function starts, a "return" or "error"
line when it ends, joined by "id". "parent" rebuilds the tree and "turn" names the chat turn.
Secrets are redacted as in the turn trace. Read it with scripts/trace_show.py.
"""
from __future__ import annotations

import atexit
import itertools
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ENV_VAR = "REBAR_GRAPH_TRACE_CALLS"
ROOT = str(Path(__file__).resolve().parents[2]) + os.sep
# other checkouts to follow too, such as the record engine's server (":" separated)
ROOTS = (ROOT, *(str(Path(p)) + os.sep for p in os.environ.get("REBAR_TRACE_ROOTS", "").split(":")
                 if p))
_SKIP = (__file__, str(Path(__file__).with_name("trace.py")))
_OUTSIDE = (os.sep + ".venv" + os.sep, "site-packages")
FLUSH_AT = 400
REDACTED = "[redacted]"
_local = threading.local()
_ids = itertools.count(1)
_buffers: list[list[str]] = []
_lock = threading.Lock()
_folder: Path | None = None
_names: dict = {}
_latest = ""
_secrets: set[str] = set()  # credentials seen: later calls often carry only a piece of one
PIECE = 8
LONGEST = 200


def _clean(text: str) -> str:
    text = text[:2 * LONGEST]  # a whole web page is not scanned on every call
    for found in SECRET_SHAPE_RE.findall(text):
        _secrets.add(found.lower())
    text = SECRET_SHAPE_RE.sub(REDACTED, text)
    if _secrets:
        for word in set(re.findall(r"[A-Za-z0-9_+/=-]{%d,}" % PIECE, text)):
            if any(word.lower() in secret for secret in _secrets):
                text = text.replace(word, REDACTED)
    return text


def set_turn(turn: str) -> None:
    global _latest
    _local.turn = _latest = turn
    if _folder is not None:  # another process (the record engine) reads the turn from here
        (_folder / "current_turn").write_text(turn, encoding="utf-8")


def _turn() -> str:
    """This thread's turn; else the last one opened, here or by the server that spawned us.
    Right for one request at a time, which is how a turn is traced."""
    got = getattr(_local, "turn", "") or _latest
    if got or _folder is None:
        return got
    try:
        return (_folder / "current_turn").read_text(encoding="utf-8")
    except OSError:
        return ""


def _wanted(code) -> str | None:
    name = _names.get(code, "")
    if name == "":
        path = code.co_filename
        root = next((r for r in ROOTS if path.startswith(r)), "")
        ours = bool(root) and path not in _SKIP and not any(x in path for x in _OUTSIDE)
        name = (f"{path[len(root):]}:{code.co_qualname}:{code.co_firstlineno}"
                if ours and not code.co_name.startswith("<") else None)
        _names[code] = name
    return name


def _state():
    if not hasattr(_local, "stack"):
        _local.stack, _local.lines, _local.busy, _local.paused = [], [], False, {}
        with _lock:
            _buffers.append(_local.lines)
    return _local


def _safe(value, depth: int = 0):
    """A short copy that never runs the object's own code: other objects show as their type."""
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, str):
        text = _clean(str.__str__(value))
        return text if len(value) <= LONGEST else f"{text[:LONGEST]}...[+{len(value) - LONGEST}]"
    if depth < 3 and type(value) in (dict, list, tuple):
        if type(value) is dict:
            return {str(k)[:60]: REDACTED if _KEY_SECRET_RE.search(str(k).replace("_", " "))
                    else _safe(v, depth + 1) for k, v in list(value.items())[:12]}
        out = [_safe(v, depth + 1) for v in value[:12]]
        return out + [f"[+{len(value) - 12}]"] if len(value) > 12 else out
    return f"<{type(value).__name__}>"


def _write(state, record: dict) -> None:
    state.lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str))
    if len(state.lines) >= FLUSH_AT or not state.stack:
        _flush(state.lines)


def _flush(lines: list[str]) -> None:
    if not lines:
        return
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _lock:
        text = "\n".join(lines) + "\n"
        lines.clear()
        with open(_folder / f"calls-{day}-{os.getpid()}.jsonl", "a", encoding="utf-8") as out:
            out.write(text)


def _start(code, offset):
    name = _wanted(code)
    if name is None:
        return sys.monitoring.DISABLE
    state = _state()
    if state.busy:
        return None
    state.busy = True
    try:
        frame = sys._getframe(1)
        count = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 4) \
            + bool(code.co_flags & 8)
        args = {a: "<self>" if a in ("self", "cls") else _safe(frame.f_locals.get(a))
                for a in code.co_varnames[:count]}
        call = next(_ids)
        parent = state.stack[-1][0] if state.stack else 0
        state.stack.append((call, code, time.perf_counter()))
        _write(state, {"ts": time.time(), "type": "call", "id": call, "parent": parent,
                       "turn": _turn(), "thread": threading.current_thread().name,
                       "fn": name, "args": args})
    finally:
        state.busy = False
    return None


def _end(code, kind: str, key: str, value) -> None:
    state = _state()
    if state.busy or not state.stack:
        return
    state.busy = True
    try:
        for at in range(len(state.stack) - 1, -1, -1):
            if state.stack[at][1] is code:
                call, _, began = state.stack[at]
                del state.stack[at:]
                _write(state, {"ts": time.time(), "type": kind, "id": call, "fn": _names[code],
                               "ms": round((time.perf_counter() - began) * 1000, 3), key: value})
                break
    finally:
        state.busy = False


def _returned(code, offset, value):
    if _wanted(code) is None:
        return sys.monitoring.DISABLE
    _end(code, "return", "result", _safe(value))
    return None


def _raised(code, offset, error):
    if _wanted(code) is not None:  # this event cannot be switched off per function
        _end(code, "error", "error", f"{type(error).__name__}: {_safe(str(error))}")


def _yielded(code, offset, value):
    """A generator steps out: what runs next is not its child."""
    if _wanted(code) is None:
        return sys.monitoring.DISABLE
    state = _state()
    for at in range(len(state.stack) - 1, -1, -1):
        if state.stack[at][1] is code:
            state.paused.setdefault(code, []).append(state.stack.pop(at))
            break
    return None


def _resumed(code, offset):
    if _wanted(code) is None:
        return sys.monitoring.DISABLE
    state = _state()
    if state.paused.get(code):
        state.stack.append(state.paused[code].pop())
    return None


def install() -> bool:
    """Start logging if asked to. Safe to call more than once."""
    global _folder
    target = os.environ.get("REBAR_GRAPH_TRACE_DIR")
    if os.environ.get(ENV_VAR, "0") != "1" or not target:
        return False
    monitor = sys.monitoring
    if monitor.get_tool(monitor.PROFILER_ID) == "rebar-calls":
        return True
    # not from organ.graph.trace: it may be the module whose import brought us here
    global _KEY_SECRET_RE, SECRET_SHAPE_RE
    from core_py.shared import SECRET_RE, SECRET_SHAPE_RE

    _KEY_SECRET_RE = re.compile(SECRET_RE.pattern, re.IGNORECASE)

    if monitor.get_tool(monitor.PROFILER_ID) == "rebar-calls":  # the import above installed
        return True
    _folder = Path(target)
    _folder.mkdir(parents=True, exist_ok=True)
    monitor.use_tool_id(monitor.PROFILER_ID, "rebar-calls")
    events = monitor.events
    for event, handler in ((events.PY_START, _start), (events.PY_RETURN, _returned),
                           (events.PY_UNWIND, _raised), (events.PY_YIELD, _yielded),
                           (events.PY_RESUME, _resumed)):
        monitor.register_callback(monitor.PROFILER_ID, event, handler)
    monitor.set_events(monitor.PROFILER_ID, events.PY_START | events.PY_RETURN | events.PY_UNWIND
                       | events.PY_YIELD | events.PY_RESUME)
    atexit.register(lambda: [_flush(lines) for lines in _buffers])
    return True
