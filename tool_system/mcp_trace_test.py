"""mcp_trace gates: off by default, one bounded line when on, a failing
writer cannot change the answer, and no record text reaches the output."""
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_MCP_TOOLS"] = "1"
os.environ.pop("REBAR_MCP_TRACE", None)

ROOT = tempfile.mkdtemp(prefix="mcp_trace_")
TRACE = os.path.join(ROOT, "trace.jsonl")
os.environ["REBAR_MCP_TRACE_PATH"] = TRACE

import api_mcp_turn as amt  # noqa: E402
import mcp_client as mc  # noqa: E402
import mcp_trace_writer as mtw  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def fn(name, desc, props=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props or {}}}}


TOOLS = [
    fn("get_time", "Return the current time and date."),
    fn("notes_read", "Read one note by id.", {"id": {"type": "string"}}),
]
ANSWER = {"content": "the same answer", "tool_calls": None, "trace": ""}


def fresh():
    ctl = ToolCtl(user="trace-test", data=ROOT)
    ctl.route = lambda text: None
    return ctl


def clear_trace():
    try:
        os.remove(TRACE)
    except OSError:
        pass


def trace_lines(text):
    return [ln for ln in text.splitlines() if ln.startswith("mcp trace")]


def turn(text, tools=TOOLS):
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        got = amt._mcp_turn(fresh(), text, tools, [])
    return got, buf.getvalue()


_orig_turn = mc.turn
mc.turn = lambda *a, **k: dict(ANSWER)
try:
    gate("the default trace path honours the platform temp dir",
         mtw.DEFAULT_PATH == os.path.join(tempfile.gettempdir(),
                                         "rebar_mcp_trace.jsonl"),
         mtw.DEFAULT_PATH)
    # 1. off unless REBAR_MCP_TRACE=1
    clear_trace()
    off_got, off_out = turn("what time is it now")
    gate("tracing off by default writes no trace line",
         trace_lines(off_out) == [], off_out)
    gate("tracing off by default writes no trace file",
         not os.path.exists(TRACE) or os.path.getsize(TRACE) == 0)
    gate("tracing off leaves the turn's answer unchanged",
         off_got == ANSWER, off_got)

    # 2. on writes the offered-tool array for one turn
    os.environ["REBAR_MCP_TRACE"] = "1"
    clear_trace()
    on_got, on_out = turn("what time is it now")
    line = next((ln for ln in on_out.splitlines()
                 if ln.startswith("mcp trace offered=")), "")
    gate("tracing on writes the offered-tool array for one turn",
         "offered=2" in line and "get_time" in line
         and "notes_read" in line, on_out)
    gate("tracing on keeps the turn's answer", on_got == ANSWER, on_got)
    row = {}
    if os.path.exists(TRACE):
        row = json.loads(open(TRACE).read().splitlines()[-1])
    gate("the trace file carries tool names, not record text",
         [t["name"] for t in row.get("tools") or []]
         == ["get_time", "notes_read"] and "text" not in row, row)

    # 3. a raising writer cannot change the answer
    _orig_dump = mtw.dump

    def boom(*a, **k):
        raise OSError("No space left on device")

    mtw.dump = boom
    try:
        raised_got, raised_out = turn("what time is it now")
    finally:
        mtw.dump = _orig_dump
    gate("a writer that raises still answers the turn identically",
         raised_got == on_got and "Traceback" not in raised_out, raised_got)

    class Closed:
        def write(self, text):
            raise OSError("Bad file descriptor")

        def flush(self):
            raise OSError("Bad file descriptor")

    _saved = sys.stderr
    sys.stderr = Closed()
    try:
        closed_got = amt._mcp_turn(fresh(), "what time is it now", [], [])
    finally:
        sys.stderr = _saved
    gate("a closed stderr does not take the turn down",
         closed_got == ANSWER, closed_got)

    # 4. no record or secret text in either stream
    clear_trace()
    text = ("read my note NOTE: passport X1234567 and card "
            "4111 1111 1111 1111")
    _secret_got, secret_out = turn(text)
    blob = secret_out + (open(TRACE).read() if os.path.exists(TRACE) else "")
    gate("no record or secret text appears in trace output",
         all(marker not in blob
             for marker in ("4111", "X1234567", "passport")), blob)

    # 5. the file is bounded even when rows keep coming
    _orig_max = mtw.MAX_BYTES
    mtw.MAX_BYTES = 400
    try:
        clear_trace()
        for _ in range(50):
            mtw.dump(fresh(), "x", TOOLS, [], None, None)
        size = os.path.getsize(TRACE)
    finally:
        mtw.MAX_BYTES = _orig_max
    gate("the trace file stays under its size bound", 0 < size <= 400, size)

    # 6. a planted symlink is not followed
    if hasattr(os, "O_NOFOLLOW") and hasattr(os, "symlink"):
        target = os.path.join(ROOT, "target")
        link = os.path.join(ROOT, "link.jsonl")
        with open(target, "w") as fh:
            fh.write("keep")
        os.symlink(target, link)
        os.environ["REBAR_MCP_TRACE_PATH"] = link
        try:
            mtw.dump(fresh(), "x", TOOLS, [], None, None)
            leaked = open(target).read()
        finally:
            os.environ["REBAR_MCP_TRACE_PATH"] = TRACE
        gate("the trace never follows a symlink", leaked == "keep", leaked)
finally:
    mc.turn = _orig_turn


    # 5. web-on-miss: a plain world question is left for the web fallback,
    # not handed to a lexical harness-tool match (e.g. glob via "whose").
    class _AutoWebQuestion:
        _auto_web = True
        def route(self, text):
            return None
        def _settings_load(self):
            return {"auto_web": True}
    _saved = mc.turn
    _calls = []
    mc.turn = lambda *a, **k: (_calls.append(a) or dict(ANSWER))
    try:
        _got = amt._mcp_turn(
            _AutoWebQuestion(), "Who was Washington?",
            [fn("glob", "Find files, not directories, whose paths match a glob pattern.")],
            [])
    finally:
        mc.turn = _saved
    gate("web-on-miss leaves a world question to the web fallback",
         _got is None and _calls == [], (_got, _calls))

print("FAILURES: %d" % len(FAILS) if FAILS else "MCP-TRACE-OK")
sys.exit(1 if FAILS else 0)
