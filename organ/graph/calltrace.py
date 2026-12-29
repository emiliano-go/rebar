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
import queue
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
MAX_BYTES_DEFAULT_MB = 256
REDACTED = "[redacted]"
_local = threading.local()
_ids = itertools.count(1)
_buffers: list[list[dict]] = []
_lock = threading.Lock()
_folder: Path | None = None
_names: dict = {}
_latest = ""
_secrets: set[str] = set()  # credentials seen: later calls often carry only a piece of one
_FULL = False
_MAX_BYTES = MAX_BYTES_DEFAULT_MB * 1024 * 1024
_QUEUE: queue.Queue = queue.Queue()
_WRITER: threading.Thread | None = None
_STOP = object()
_LOCAL_EVENTS = None
_SEGMENT_BYTES = 4 * 1024 * 1024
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
        if ours and not _FULL:
            ours = _entry(path[len(root):], code)
        name = (f"{path[len(root):]}:{code.co_qualname}:{code.co_firstlineno}"
                if ours and not code.co_name.startswith("<") else None)
        _names[code] = name
    return name


def _entry(rel: str, code) -> bool:
    """Default filter: big-loop moves and public organ entry points, not every helper."""
    rel = rel.replace(os.sep, "/")
    if rel.startswith("tool_system/loop_moves/") or rel == "organ/graph/big_loop.py":
        return True
    if not rel.startswith("organ/"):
        return False
    qual = code.co_qualname
    if "<locals>" in qual:
        return False
    return not qual.rsplit(".", 1)[-1].startswith("_")


def _state():
    if not hasattr(_local, "stack"):
        _local.stack, _local.lines, _local.busy, _local.paused = [], [], False, {}
        with _lock:
            _buffers.append(_local.lines)
    return _local


class _Str:
    __slots__ = ("text", "length")

    def __init__(self, text: str, length: int | None = None):
        self.text = text[:2 * LONGEST]
        self.length = len(text) if length is None else length


class _Map:
    __slots__ = ("items",)

    def __init__(self, items):
        self.items = items


class _List:
    __slots__ = ("items", "extra")

    def __init__(self, items, extra: int = 0):
        self.items = items
        self.extra = extra


def _snapshot(value, depth: int = 0):
    """Copy arguments/results cheaply on the request thread; redact and encode later."""
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, str):
        text = str.__str__(value)
        return _Str(text, len(text))
    if depth < 3 and type(value) in (dict, list, tuple):
        if type(value) is dict:
            return _Map([(str(k)[:60], _snapshot(v, depth + 1))
                         for k, v in list(value.items())[:12]])
        return _List([_snapshot(v, depth + 1) for v in value[:12]],
                     max(0, len(value) - 12))
    return _Str(f"<{type(value).__name__}>")


def _redact(value):
    if isinstance(value, _Str):
        text = _clean(value.text)
        return text if value.length <= LONGEST else f"{text[:LONGEST]}...[+{value.length - LONGEST}]"
    if isinstance(value, _Map):
        out = {}
        for key, item in value.items:
            if _KEY_SECRET_RE.search(key.replace("_", " ")):
                out[_clean(key)] = REDACTED
            else:
                out[_clean(key)] = _redact(item)
        return out
    if isinstance(value, _List):
        out = [_redact(v) for v in value.items]
        return out + [f"[+{value.extra}]"] if value.extra else out
    if type(value) is dict:
        return {key: _redact(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return _clean(value)
    return value


def _safe(value, depth: int = 0):
    """Compatibility helper; request hooks use `_snapshot` and redact in the writer."""
    return _redact(_snapshot(value, depth))


def _write(state, record: dict) -> None:
    state.lines.append(record)
    if len(state.lines) >= FLUSH_AT or not state.stack:
        _flush(state.lines)


def _flush(lines: list[dict]) -> None:
    if not lines:
        return
    batch = list(lines)
    lines.clear()
    _QUEUE.put(batch)


def _enforce_cap(current: Path | None) -> None:
    """Keep the trace folder under the cap by dropping the oldest whole files."""
    if _MAX_BYTES <= 0 or _folder is None:
        return
    try:
        files = []
        for path in _folder.iterdir():
            if not path.is_file() or path.name == "current_turn":
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            files.append((path, stat.st_size, stat.st_mtime))
        files.sort(key=lambda item: (item[2], item[0].name))
        total = sum(size for _, size, _ in files)
        if total <= _MAX_BYTES:
            return
        for path, size, _ in files:
            if total <= _MAX_BYTES:
                break
            if path == current:
                continue
            path.unlink(missing_ok=True)
            total -= size
        if total > _MAX_BYTES and current is not None and current.exists():
            size = current.stat().st_size
            if size > _MAX_BYTES:
                data = current.read_bytes()[-_MAX_BYTES:]
                cut = data.find(b"\n")
                if cut >= 0:
                    data = data[cut + 1:]
                current.write_bytes(data)
    except OSError:
        pass


def _writer_loop() -> None:
    pending: list[dict] = []
    seq = 0
    day = ""
    current: Path | None = None
    current_size = 0

    def rotate() -> None:
        nonlocal seq, day, current, current_size
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != day:
            day, seq = today, 0
        while True:
            seq += 1
            name = (f"calls-{day}-{os.getpid()}.jsonl" if seq == 1
                    else f"calls-{day}-{seq:04d}-{os.getpid()}.jsonl")
            path = _folder / name
            if not path.exists():
                current = path
                current_size = 0
                return

    def write_text(text: str) -> None:
        nonlocal current, current_size
        if _folder is None or not text:
            return
        lines = text.splitlines(keepends=True)
        buf: list[str] = []
        buf_bytes = 0

        def flush_buf() -> None:
            nonlocal current, current_size, buf, buf_bytes
            if not buf:
                return
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if current is None or day != today:
                rotate()
            if current_size > 0 and current_size + buf_bytes > _SEGMENT_BYTES:
                rotate()
            with open(current, "a", encoding="utf-8") as out:
                out.write("".join(buf))
            current_size += buf_bytes
            buf, buf_bytes = [], 0

        for line in lines:
            n = len(line.encode("utf-8"))
            if current is None:
                rotate()
            if buf and current_size + buf_bytes + n > _SEGMENT_BYTES:
                flush_buf()
            if current_size > 0 and current_size + n > _SEGMENT_BYTES:
                flush_buf()
            buf.append(line)
            buf_bytes += n
            if current_size + buf_bytes >= _SEGMENT_BYTES:
                flush_buf()
        flush_buf()

    def write_pending() -> None:
        nonlocal pending
        if not pending or _folder is None:
            return
        records, pending = pending, []
        lines = []
        try:
            for record in records:
                redacted = {key: _redact(value) for key, value in record.items()}
                lines.append(json.dumps(redacted, ensure_ascii=False,
                                        separators=(",", ":"), default=str))
            write_text("\n".join(lines) + "\n")
            _enforce_cap(current)
        except Exception as exc:
            sys.stderr.write("calltrace write failed: %s\n" % exc)
            sys.stderr.flush()

    while True:
        try:
            item = _QUEUE.get(timeout=0.2)
        except queue.Empty:
            write_pending()
            continue
        if item is _STOP:
            write_pending()
            break
        pending.extend(item)
        if len(pending) >= FLUSH_AT:
            write_pending()


def _shutdown() -> None:
    for lines in list(_buffers):
        _flush(lines)
    if _WRITER is not None and _WRITER.is_alive():
        _QUEUE.put(_STOP)
        _WRITER.join(timeout=5)


def _start(code, offset):
    name = _wanted(code)
    if name is None:
        return sys.monitoring.DISABLE
    sys.monitoring.set_local_events(sys.monitoring.PROFILER_ID, code, _LOCAL_EVENTS)
    state = _state()
    if state.busy:
        return None
    state.busy = True
    try:
        frame = sys._getframe(1)
        count = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 4) \
            + bool(code.co_flags & 8)
        args = {a: "<self>" if a in ("self", "cls") else _snapshot(frame.f_locals.get(a))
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
    _end(code, "return", "result", _snapshot(value))
    return None


def _raised(code, offset, error):
    if not getattr(_local, "stack", None):
        return
    if _wanted(code) is not None:  # this event cannot be switched off per function
        _end(code, "error", "error", _snapshot(f"{type(error).__name__}: {str(error)}"))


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
    global _folder, _FULL, _MAX_BYTES, _SEGMENT_BYTES, _WRITER, _LOCAL_EVENTS
    target = os.environ.get("REBAR_GRAPH_TRACE_DIR")
    raw = os.environ.get(ENV_VAR, "0").strip().lower()
    if raw in ("", "0", "false", "off", "no") or not target:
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
    _FULL = (os.environ.get("REBAR_GRAPH_TRACE_FULL", "0").strip().lower()
             in ("1", "true", "yes", "on") or raw in ("full", "2"))
    max_bytes = os.environ.get("REBAR_GRAPH_TRACE_MAX_BYTES")
    if max_bytes is not None:
        _MAX_BYTES = max(1, int(max_bytes))
    else:
        _MAX_BYTES = max(1, int(float(os.environ.get(
            "REBAR_GRAPH_TRACE_MAX_MB", str(MAX_BYTES_DEFAULT_MB))) * 1024 * 1024))
    _SEGMENT_BYTES = max(1, min(4 * 1024 * 1024, _MAX_BYTES // 4))
    _WRITER = threading.Thread(target=_writer_loop, name="rebar-calltrace-writer", daemon=True)
    _WRITER.start()
    monitor.use_tool_id(monitor.PROFILER_ID, "rebar-calls")
    events = monitor.events
    _LOCAL_EVENTS = events.PY_RETURN | events.PY_YIELD | events.PY_RESUME
    for event, handler in ((events.PY_START, _start), (events.PY_RETURN, _returned),
                           (events.PY_UNWIND, _raised), (events.PY_YIELD, _yielded),
                           (events.PY_RESUME, _resumed)):
        monitor.register_callback(monitor.PROFILER_ID, event, handler)
    monitor.set_events(monitor.PROFILER_ID, events.PY_START | events.PY_UNWIND)
    atexit.register(_shutdown)
    return True
