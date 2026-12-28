"""Typed span extraction and argument binding from user text."""
from core_py.loud import fell_back as _fell_back
import json

import os

import re
from .primitives import CUE, DATE_HINT, EMAIL, FIELD_CUES, GLOB, GLOB_HINT, MONEY_HINT, NUM_HINT, PATHISH, QUOTED, REPOISH, RE_MONEY, RE_MONEY_BARE, RE_NUM, TIME_HINT, TRAIL, URL
from .ranking import SQL_SHAPE, _NEVER_URL_ARGS, _core_lib, _is_sql_arg

def _after(text, cues, limit=70):
    """The span that follows one of these cues, trimmed at the clause edge."""
    for c in cues:
        m = re.search(r"\b%s\b\s*[:,]?\s+([^,.;!?]{2,%d})"
                      % (re.escape(c), limit), text, re.I)
        if m:
            span = m.group(1).strip()
            return TRAIL.sub("", span).strip() or span
    return None

def _sql_span(text):
    """The SQL statement in the turn, whole, for a query-shaped argument.

    Clause-bounded phrase capture stops at the first comma, which turns
    ``SELECT id, title FROM notes`` into ``SELECT id``. A SQL argument is one
    statement, so it starts at the SQL keyword and runs to the end of what the
    person wrote, minus trailing punctuation and politeness.
    """
    m = SQL_SHAPE.search(text or "")
    if not m:
        return None
    span = (text or "")[m.start():].strip().strip("`'\" ")
    span = re.sub(r"\s+(?:please|thanks|thank you)\.?$", "", span, flags=re.I)
    span = span.rstrip(" \t\r\n`'\".,;:")
    return span or None

_CODE_ARG_RE = re.compile(r"\b(?:code|python|script|program)\b", re.I)

_CODE_RUN_RE = re.compile(r"\b(?:run|runs|exec|execute|eval|snippet)\b", re.I)

_RECIPIENT_ARGS = {"to", "cc", "bcc", "from", "reply_to", "recipient",
                   "email", "address"}

_PATH_ARG_RE = re.compile(r"\b(?:path|file|dir|folder|directory)\b", re.I)

def _is_code_arg(name, hint):
    """True when an argument carries executable code, not an error code."""
    h = hint or ""
    return bool(_CODE_ARG_RE.search(h) and _CODE_RUN_RE.search(h))

def _code_span(text):
    """The code the person supplied: a quoted span, else a code cue tail.

    The tail is deliberately taken whole: clause punctuation inside a program
    (``range(1,11)``) is code, not the end of a phrase.  A missing cue returns
    None so an ordinary "what is the code" request keeps its previous-result
    binding instead of swallowing the rest of the sentence.
    """
    m = QUOTED.search(text or "")
    if m:
        return m.group(1).strip() or None
    for cue in ("python", "code", "script", "program"):
        m = re.search(r"\b%s\b\s*[:=]?\s*" % cue, text or "", re.I)
        if not m:
            continue
        span = (text or "")[m.end():].strip()
        span = re.sub(r"\s+(?:please|thanks|thank you)\.?$", "", span,
                      flags=re.I)
        if span:
            return span
    return None

def _email_span(text):
    m = EMAIL.search(text or "")
    return m.group(0) if m else None

def _is_email_arg(name, hint, text):
    low = str(name or "").lower()
    if re.search(r"\be-?mail\b|\bmail\b|\baddress\b|\brecipient\b",
                 hint or "", re.I):
        return True
    return low in _RECIPIENT_ARGS and _email_span(text) is not None

def _is_path_arg(name, hint):
    return (str(name or "").lower() in
            ("path", "file", "filepath", "file_path", "dir", "directory",
             "folder")
            or bool(_PATH_ARG_RE.search(hint or "")))

def _path_span(text):
    m = QUOTED.search(text or "")
    if m and re.search(r"[/\\]", m.group(1)):
        return m.group(1).strip().rstrip(".,;:")
    m = PATHISH.search(text or "")
    if m:
        return m.group(1).rstrip(".,;:")
    return None

def _typed_string_span(name, hint, text):
    """A whole-span value for an argument whose type has its own grammar.

    Clause-bounded phrase capture is right for titles and subjects, but it
    cuts code at the first comma, SQL at its first comma, and a dotted path
    at its first dot.  These arguments get their type's own span, shared by
    the Rust and Python binder paths so both bind the same value.
    """
    if _is_sql_arg(name, hint):
        span = _sql_span(text)
        if span:
            return span
    if _is_code_arg(name, hint):
        span = _code_span(text)
        if span:
            return span
    if _is_email_arg(name, hint, text):
        span = _email_span(text)
        if span:
            return span
    if _is_path_arg(name, hint):
        span = _path_span(text)
        if span:
            return span
    return None

def _phrase(text, hint=""):
    """A contiguous span of the user's own words, for a plain string argument.

    Contiguous on purpose: the value has to be something the user actually
    said, not a sentence assembled out of their vocabulary.
    """
    m = QUOTED.search(text)
    if m:
        return m.group(1).strip()
    if GLOB_HINT.search(hint or ""):
        # A pattern argument takes the wildcard the person typed. Falling
        # through to the path branch below bound `/tmp` as search_files'
        # glob because its description mentions "files".
        m = GLOB.search(text)
        if m:
            return m.group(1).rstrip(".,;:")
    if re.search(r"path|file|dir|folder", hint, re.I):
        m = PATHISH.search(text)
        if m:
            return m.group(1).rstrip(".,;:")
    if re.search(r"repo|repository|project", hint, re.I):
        m = REPOISH.search(text)
        if m:
            return m.group(1).rstrip(".,;:")
    for c in CUE:
        m = re.search(r"\b%s\s+([^,.;!?]{2,70})" % c, text, re.I)
        if m:
            span = m.group(1).strip()
            return (TRAIL.sub("", span).strip() or span)
    return None

def _bool(text, ps):
    low = text.lower()
    if re.search(r"\b(no|false|not|don'?t|never)\b", low):
        return False
    if re.search(r"\b(yes|true|always|do)\b", low):
        return True
    return ps.get("default") if isinstance(ps.get("default"), bool) else None

def _money(text):
    """A figure the words actually state: marked, spent, or plainly given."""
    m = RE_MONEY.search(text)
    if m is not None:
        return m.group(1) or m.group(2)
    m = RE_MONEY_BARE.search(text)
    if m is not None:
        return m.group(1).replace(",", ".")
    return None

def _extract_python(ctl, text, f, refused=None):
    """Schema-typed arguments, every one a substring of what the user said.

    Returns (args, missing). When a required argument cannot be found, the
    caller must refuse: a call with a guessed subject is worse than no call.

    `refused` is an optional list that receives one record per value the copy
    gate dropped: the argument's name, the value, and why. Leaving it out
    changes nothing, which is what makes it safe to leave off. Passing it lets
    a caller tell "the person did not say it" apart from "the person said
    something else and the gate would not pass it on" - today both are the same
    silence - and a third party can check each record without trusting the
    caller, because the claim in every one is simply that the text does not
    contain the value (plan sections 2.14 and 10.10).
    """
    params = f.get("parameters") or {}
    props = params.get("properties") or {}
    required = params.get("required") or []
    args = {}
    used_numbers = set()   # spans of numeric matches already bound
    used_values = set()    # path/glob values already bound to another argument
    for name, ps in props.items():
        if not isinstance(ps, dict):
            ps = {}
        typ = ps.get("type") or "string"
        hint = "%s %s" % (name, ps.get("description") or "")
        val = None
        derived = False
        enum = ps.get("enum")
        if isinstance(enum, list) and enum:
            low = text.lower()
            for e in enum:
                if isinstance(e, str) and re.search(
                        r"\b%s\b" % re.escape(e.lower()), low):
                    val = e
                    break
        if val is None and typ in ("number", "integer"):
            raw = _money(text) if MONEY_HINT.search(hint) else None
            if raw is None:
                # Each numeric parameter takes the next number the person
                # said, in order: "add numbers 3 and 4" is 3 then 4, never
                # 3 twice.  Reusing the first match for every parameter
                # silently changed the meaning of a multi-number request.
                for m in RE_NUM.finditer(text):
                    if (m.start(), m.end()) not in used_numbers:
                        used_numbers.add((m.start(), m.end()))
                        raw = m.group(1)
                        break
            if raw is not None:
                val = float(raw) if ("." in raw or typ == "number") else int(raw)
        if val is None and typ == "boolean":
            val = _bool(text, ps)
        if val is None and typ == "string":
            low_name = name.lower()
            cue_span = None
            if low_name in FIELD_CUES:
                cue_span = _after(text, FIELD_CUES[low_name])
            whole_span = _typed_string_span(name, hint, text)
            if whole_span:
                # code/SQL/email/path are one argument each: the
                # clause-bounded span would stop inside them
                val = whole_span
            elif EMAIL.search(text) and re.search(r"mail|address", hint, re.I):
                val = EMAIL.search(text).group(0)
            elif (URL.search(text)
                  and low_name not in _NEVER_URL_ARGS
                  and re.search(r"url|link|href|endpoint", hint, re.I)):
                val = URL.search(text).group(0)
            elif DATE_HINT.search(hint):
                val = ctl.ex_date(text)
                derived = val is not None
            elif TIME_HINT.search(hint):
                val = ctl.ex_time(text)
                derived = val is not None
            elif MONEY_HINT.search(hint):
                val = _money(text)
                derived = val is not None
            elif NUM_HINT.search(hint):
                m = RE_NUM.search(text)
                val = m.group(1) if m is not None else None
                derived = val is not None
            elif cue_span is not None:
                # "assign to sam", "labelled urgent", "saying the login page
                # returns 500" - the argument has its own way of being said
                val = cue_span
            elif name in required or (
                    re.search(r"\b%s\b" % re.escape(name.replace("_", " ")),
                              text, re.I)
                    and re.search(r"title|name|summar|label|subject|body|"
                                  r"content|message|query|text|note|desc",
                                  hint, re.I)):
                # a free-text field takes the user's own phrase. Anything else
                # that is not required is left absent, so a title is never
                # copied into the body and an unparsed time is never the title.
                val = _phrase(text, hint)
        if val is None or val == "":
            continue
        if isinstance(val, str) and name.lower() in _NEVER_URL_ARGS:
            # an element/list argument never takes a piece of a URL: the
            # number in `http://127.0.0.1:8765/` is not a snapshot target
            _u = URL.search(text)
            if _u is not None and val and val in _u.group(0):
                continue
        if isinstance(val, str) and ("/" in val or "*" in val or "?" in val):
            # One path or pattern is one argument: letting the same span fill
            # both `path` and `pattern` silently narrowed the call.
            key = val.strip().lower()
            if key in used_values:
                if refused is not None:
                    refused.append({"argument": name, "value": val,
                                    "why": "already bound to another argument"})
                continue
        else:
            key = None
        if isinstance(val, str) and not derived:
            # the doctrine: an argument the user never said is not an argument.
            # a canonical date or time is exempt because it is the model's own
            # reading of a span the user did say - the copy gate's exemption
            if val.lower() not in text.lower():
                if refused is not None:
                    refused.append({"argument": name, "value": val,
                                    "why": "not a span of what the user said"})
                continue
        if key is not None:
            used_values.add(key)
        args[name] = val
    missing = [r for r in required if r not in args]
    return args, missing

def _repair_typed_spans(text, f, args, missing):
    """Replace a truncated typed argument with its whole-span value.

    The Rust binder owns the general span strategy; this is the narrow
    parity repair for arguments whose grammar the clause splitter cannot
    represent.  It only ever fills an argument from a span of the user's own
    text, so it adds no authority and no invented value.
    """
    props = ((f.get("parameters") or {}).get("properties") or {})
    changed = []
    for name, ps in props.items():
        if not isinstance(ps, dict):
            ps = {}
        hint = "%s %s" % (name, ps.get("description") or "")
        val = _typed_string_span(name, hint, text)
        if val is None or args.get(name) == val:
            continue
        args[name] = val
        changed.append(name)
        missing[:] = [m for m in missing if m != name]
    return args, missing, changed

def bind_arguments(ctl, text, f, previous_results=None,
                   allow_defaults=False):
    """Rust schema binder: typed IR with per-argument provenance.

    Returns the IR dict, or None when the kernel is unavailable or
    rejects the spec - callers fall back to _extract_python.
    `previous_results` are prior tool-result texts an argument may
    legitimately be copied from (provenance: previous_result);
    schema defaults bind only when allow_defaults is set.
    """
    lib = _core_lib()
    if lib is None or getattr(lib, "rb_bind_arguments", None) is None:
        return None
    import ctypes
    import datetime

    def arr(t, vals):
        a = (t * max(1, len(vals)))()
        for i, v in enumerate(vals):
            a[i] = v
        return a

    try:
        spec = json.dumps(f).encode("utf-8")
        body = (text or "").encode("utf-8")
        prevs = [str(p).encode("utf-8") for p in (previous_results or [])]
        blob = b"".join(prevs)
        off = [0]
        for p in prevs:
            off.append(off[-1] + len(p))
        today = datetime.date.today().isoformat().encode("utf-8")
        out_buf = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        rc = lib.rb_bind_arguments(
            arr(ctypes.c_uint8, spec), len(spec),
            arr(ctypes.c_uint8, body), len(body),
            arr(ctypes.c_uint8, blob), len(blob),
            arr(ctypes.c_uint32, off), len(prevs),
            1 if allow_defaults else 0,
            arr(ctypes.c_uint8, today), len(today),
            ctypes.byref(out_buf), ctypes.byref(out_len))
        if rc != 0:
            return None
        if out_len.value > 16_777_216:
            lib.rb_free_u8(out_buf, out_len.value)
            return None
        data = ctypes.string_at(out_buf, out_len.value)
        lib.rb_free_u8(out_buf, out_len.value)
        return json.loads(data.decode("utf-8"))
    except Exception:
        _fell_back()
        return None

def extract(ctl, text, f, refused=None):
    """Rust binder first (REBAR_RUST_BIND=0 forces the Python path)."""
    if os.environ.get("REBAR_RUST_BIND", "1").strip() != "0":
        ir = bind_arguments(ctl, text, f)
        if ir is not None:
            if refused is not None:
                for d in ir.get("diagnostics", []):
                    refused.append({"argument": d.get("property"),
                                    "value": None,
                                    "why": d.get("reason")})
            invalid = set(ir.get("invalid") or [])
            args = {k: v["value"] for k, v in ir["arguments"].items()
                    if k not in invalid}
            missing = list(ir["missing_required"]) + [
                p for p in ir.get("invalid", [])
                if p not in ir["missing_required"]]
            args, missing, _changed = _repair_typed_spans(
                text, f, args, missing)
            return args, missing
    return _extract_python(ctl, text, f, refused)

def _previous_results(messages):
    out = []
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "tool":
            c = m.get("content")
            out.append(c if isinstance(c, str)
                       else json.dumps(c, default=str))
    return out

def _approved_defaults(ctl):
    if os.environ.get("REBAR_MCP_APPROVED_DEFAULTS", "").strip().lower() \
            in ("1", "true", "on", "yes"):
        return True
    try:
        d = ctl._settings_load() or {}
        return d.get("mcp_approved_defaults") is True
    except Exception:
        _fell_back()
        return False

def _last_tool_message(messages):
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "tool":
            return m
        if isinstance(m, dict) and m.get("role") == "user":
            return None
    return None

def _result_text(msg):
    """Full structured text of a tool result (no 500-char truncation).

    structuredContent is preserved verbatim as JSON; plain content
    passes through whole up to a generous cap, with any cut counted.
    This text is also what later steps bind from (previous_result),
    so truncating it would silently change what can be bound.
    """
    c = msg.get("content") if isinstance(msg, dict) else msg
    if isinstance(c, dict) and "structuredContent" in c:
        body = json.dumps(c["structuredContent"], ensure_ascii=False,
                          default=str)
    elif isinstance(c, str):
        body = c.strip()
    elif c is None:
        body = ""
    else:
        body = json.dumps(c, ensure_ascii=False, default=str).strip()
    if not body:
        return "The tool came back empty."
    if len(body) <= 8000:
        return body
    return body[:8000].rstrip() + " ... (truncated %d chars)" % (
        len(body) - 8000)
