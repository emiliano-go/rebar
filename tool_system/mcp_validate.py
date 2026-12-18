"""Fail-closed argument validation before an MCP tool call.

These validators grant nothing: they only refuse an argument that cannot be
right, so the caller can retry a bounded number of times or stop honestly
instead of executing a truncated value.  The default MCP allowlist and the
write-tool hiding live in :mod:`mcp_client`; nothing here changes them.
"""
import datetime
import math
import os
import re
import sqlite3

_STRICT_EMAIL = re.compile(
    r"^([A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"
    r"(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*)"
    r"@((?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63})$")
_RECIPIENT_ARGS = {"to", "cc", "bcc", "from", "reply_to", "recipient",
                   "email", "address"}
_PATH_ARG_RE = re.compile(r"\b(?:path|file|dir|folder|directory)\b", re.I)
_CODE_ARG_RE = re.compile(r"\b(?:code|python|script|program)\b", re.I)
_CODE_RUN_RE = re.compile(r"\b(?:run|runs|exec|execute|eval|snippet)\b", re.I)
_WRITE_TOOL_RE = re.compile(
    r"\b(?:write|create|save|upload|append|edit|delete|remove|move|copy|"
    r"mkdir|touch|send|post|put|patch)\b", re.I)
_SQL_START = re.compile(
    r"^\s*(?:select|with|pragma|explain|insert|update|delete|replace)\b",
    re.I)
_SQL_SYNTAX = ("syntax error", "incomplete input", "unrecognized token",
               "you can only execute one statement", "near ")


def _hint(name, ps):
    return "%s %s" % (name, ps.get("description") or "")


def _kind(name, ps, value):
    """The validator family for one property, or None.

    The decision uses the schema first (format, type, description) and the
    bound value only where the schema is silent, e.g. a ``to`` argument whose
    value is plainly an email address.
    """
    hint = _hint(name, ps).lower()
    fmt = str(ps.get("format") or "").lower()
    typ = ps.get("type")
    low = str(name or "").lower()
    if fmt == "email" or re.search(r"\be-?mail\b|\bmail\b|\baddress\b|"
                                  r"\brecipient\b", hint):
        return "email"
    if (low in _RECIPIENT_ARGS and isinstance(value, str) and "@" in value):
        return "email"
    if (low in ("sql", "sql_query", "statement")
            or re.search(r"\bsql\b|\bstatement\b", hint)
            or (isinstance(value, str) and _SQL_START.search(value))):
        return "sql"
    if _CODE_ARG_RE.search(hint) and _CODE_RUN_RE.search(hint):
        return "code"
    if low in ("path", "file", "filepath", "file_path", "dir", "directory",
               "folder") or _PATH_ARG_RE.search(hint):
        return "path"
    if typ in ("number", "integer"):
        return "number"
    if fmt == "date" or (isinstance(value, str)
                         and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
                         and re.search(r"\bdate\b|\bday\b", hint)):
        return "date"
    return None


def _email_problem(value):
    if not isinstance(value, str):
        return "expected an email address string"
    s = value.strip()
    if len(s) > 254:
        return "email address is longer than 254 characters"
    m = _STRICT_EMAIL.fullmatch(s)
    if not m:
        return "not a complete email address: %r" % value
    if len(m.group(1)) > 64:
        return "email local part is longer than 64 characters"
    return None


def _sql_problem(value):
    if not isinstance(value, str) or not value.strip():
        return "empty SQL statement"
    if "\x00" in value:
        return "SQL statement contains a NUL byte"
    con = sqlite3.connect(":memory:")
    try:
        # EXPLAIN prepares the statement without running it.  Missing
        # tables/columns are the tool's business; only a parse failure is
        # this validator's business.
        con.execute("EXPLAIN " + value)
    except sqlite3.Error as e:
        msg = str(e).lower()
        if any(marker in msg for marker in _SQL_SYNTAX):
            return "SQL does not parse: %s" % e
    finally:
        con.close()
    return None


def _code_problem(value, name):
    if not isinstance(value, str) or not value.strip():
        return "empty code"
    try:
        compile(value, "<mcp:%s>" % name, "exec")
    except (SyntaxError, ValueError) as e:
        return "Python does not compile: %s" % e
    return None


def _path_problem(value, write_tool):
    if not isinstance(value, str) or not value.strip():
        return "empty path"
    if "\x00" in value:
        return "path contains a NUL byte"
    path = os.path.expanduser(value)
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    real = os.path.realpath(path)
    roots = [r for r in (os.environ.get("REBAR_MCP_FILE_ROOTS") or "")
             .split(os.pathsep) if r]
    if roots:
        allowed = [os.path.realpath(os.path.expanduser(r)) for r in roots]
        if not any(real == r or real.startswith(r + os.sep) for r in allowed):
            return "path is outside the configured file roots: %s" % value
    if not write_tool and not os.path.exists(path):
        return "path does not exist: %s" % value
    return None


def _number_problem(value, typ):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "expected a number, got %r" % (value,)
    if not math.isfinite(float(value)):
        return "number is not finite"
    if typ == "integer" and not float(value).is_integer():
        return "expected an integer, got %r" % (value,)
    return None


def _date_problem(value):
    if not isinstance(value, str):
        return "expected a date string"
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError as e:
        return "not an ISO date: %s" % e
    if parsed.isoformat() != value:
        return "date does not round-trip: %r != %r" % (value,
                                                       parsed.isoformat())
    return None


def validate_call(name, args, spec=None):
    """Return a clear error string for the first bad argument, else None.

    ``spec`` is the OpenAI-shaped function spec (``{"function": ...}`` or the
    inner function object).  A call with no recognisable argument family is
    accepted unchanged: this is a guard for typed values, not a new gate.
    """
    if not isinstance(args, dict):
        return "arguments must be an object"
    fn = ((spec or {}).get("function")
          if isinstance(spec, dict) and "function" in spec else (spec or {}))
    params = (fn or {}).get("parameters") or {}
    props = params.get("properties") or {}
    write_tool = bool(_WRITE_TOOL_RE.search(
        "%s %s" % (name or "", (fn or {}).get("description") or "")))
    for arg, value in args.items():
        ps = props.get(arg)
        ps = ps if isinstance(ps, dict) else {}
        kind = _kind(arg, ps, value)
        problem = None
        if kind == "email":
            problem = _email_problem(value)
        elif kind == "sql":
            problem = _sql_problem(value)
        elif kind == "code":
            problem = _code_problem(value, name)
        elif kind == "path":
            problem = _path_problem(value, write_tool)
        elif kind == "number":
            problem = _number_problem(value, ps.get("type"))
        elif kind == "date":
            problem = _date_problem(value)
        if problem:
            return "%s: %s" % (arg, problem)
    return None
