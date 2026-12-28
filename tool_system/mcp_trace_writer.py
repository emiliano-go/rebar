"""Write the served tool set for REBAR_MCP_TRACE sessions to bounded output.

Diagnostic only: off unless REBAR_MCP_TRACE=1, and every failure is swallowed
so a full disk, a closed stderr or a malformed tool entry can never change a
turn's answer. The file carries tool names and policy facts, never the user's
text or a record's contents, and stops growing at MAX_BYTES.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import stat
import sys
import tempfile

MAX_BYTES = 1_000_000
MAX_TOOLS = 100
DEFAULT_PATH = os.path.join(tempfile.gettempdir(), "rebar_mcp_trace.jsonl")


def enabled():
    """Whether tracing was asked for; only the exact value 1 turns it on."""
    return os.environ.get("REBAR_MCP_TRACE") == "1"


def trace_path():
    """Where the bounded trace file goes; a test points this at its scratch."""
    return os.environ.get("REBAR_MCP_TRACE_PATH") or DEFAULT_PATH


def stderr(line):
    """Write one trace line to stderr; closed or full stderr is not an error."""
    if not enabled():
        return
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
    except Exception:
        _fell_back()
        pass


def trace_tools(tools, permit=None):
    """One bounded stderr line naming the offered tools and the permitted set."""
    if not enabled():
        return
    try:
        import mcp_client
        offered = list(tools or [])
        shown = offered[:MAX_TOOLS]
        names = [(mcp_client._fn(t) or {}).get("name") for t in shown]
        kept = []
        for name, tool in zip(names, shown):
            fn = mcp_client._fn(tool)
            if fn is None:
                continue
            if permit is None:
                kept.append(name)
                continue
            try:
                if permit(fn):
                    kept.append(name)
            except Exception:
                _fell_back()
                continue
        stderr("mcp trace offered=%d names=%s permitted=%s\n"
               % (len(offered), json.dumps(names), json.dumps(kept)))
    except Exception:
        _fell_back()
        pass


def _row(mcp_client, tool, text, permit):
    """One tool's policy facts; no description text and no argument values."""
    fn = mcp_client._fn(tool)
    if fn is None:
        return None
    described = " ".join((str(fn.get("name") or ""),
                          str(fn.get("description") or "")))
    words = mcp_client._word_set(described)
    try:
        permitted = bool(permit(fn)) if permit else None
    except Exception:
        _fell_back()
        permitted = None
    try:
        coverage = round(mcp_client._name_coverage_ratio(fn, text), 2)
    except Exception:
        _fell_back()
        coverage = None
    try:
        risk = mcp_client.tool_risk(fn)
    except Exception:
        _fell_back()
        risk = None
    return {"name": fn.get("name"),
            "destructive_hit": sorted(words & mcp_client.DESTRUCTIVE_WORDS),
            "risk": risk,
            "permitted": permitted,
            "coverage": coverage}


def _append(row):
    """Append one JSON row under the size bound; O_NOFOLLOW blocks a planted link."""
    data = (json.dumps(row, default=str) + "\n").encode("utf-8", "replace")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(trace_path(), flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return
        if info.st_size + len(data) > MAX_BYTES:
            return
        os.write(fd, data)
    finally:
        os.close(fd)


def dump(controller, text, tools, messages, permit, profile):
    """Append the served tool set for this turn; never raises, never logs text."""
    if not enabled():
        return
    try:
        import mcp_client
        rows = []
        for tool in list(tools or [])[:MAX_TOOLS]:
            row = _row(mcp_client, tool, text or "", permit)
            if row is not None:
                rows.append(row)
        _append({"profile": profile,
                 "text_len": len(text or ""),
                 "tools": rows})
    except Exception:
        _fell_back()
        return


def trace_turn(controller, text, tools, messages):
    """The single entry point a turn calls; computes policy and never raises."""
    if not enabled():
        return
    permit, profile = None, None
    try:
        import mcp_client
        permit, profile = mcp_client.profile_permit(controller)
    except Exception:
        _fell_back()
        pass
    trace_tools(tools, permit)
    dump(controller, text, tools, messages, permit, profile)
