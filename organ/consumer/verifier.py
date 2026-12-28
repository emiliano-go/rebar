"""Independent symbolic verifier for bound tool arguments and answers.

This is a checker, not a generator: it never reads the question to produce
a value.  It takes a value produced elsewhere - a bound tool argument, or an
answer sentence - and decides whether that value is *valid* under constraints
that are decidable without a model:

* tool arguments: the function's JSON Schema (required, type, enum,
  container shape, date format, units) plus the schema's own description;
* answers: whether the answer is grounded in the evidence, whether its
  numbers are stated operands or the result of the arithmetic the question
  asks for, whether a count can exceed the mentions the evidence contains,
  and whether a date is consistent with the question date.

Every rule appends a :class:`Check` carrying its provenance (``schema``,
``description``, ``evidence``, ``arithmetic``, ``question``), and the verdict
is one of:

``accept``  the value satisfies every decidable rule;
``reject``  a rule failed; ``repair`` carries the deterministic correction
            when one exists (the caller decides whether to apply it);
``ask``     the verifier cannot decide (a required value is absent, an
            enum near-miss is ambiguous) and the caller must ask.

The organ is deliberately separate from extraction and from the answer
model, and it is opt-in: the integrations read ``REBAR_VERIFIER=1`` (with
``REBAR_VERIFIER_ARGS`` / ``REBAR_VERIFIER_ANSWER`` / ``REBAR_VERIFIER_REPAIR``
/ ``REBAR_VERIFIER_ABSTAIN`` as ablations), so the default pipeline is
unchanged.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

ACCEPT, REJECT, ASK = "accept", "reject", "ask"
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

_DROP = object()


# ------------------------------------------------------------------ verdict

@dataclass(frozen=True)
class Check:
    """One rule's outcome, with where the constraint came from."""
    rule: str
    target: str
    status: str
    detail: str = ""
    provenance: str = "schema"


@dataclass
class Verdict:
    """The verifier's decision on one value.

    ``decision`` is the verdict on the value *as given*: accept (valid),
    reject (invalid; ``repair`` may hold a deterministic correction) or ask
    (undecidable here).  ``checks`` is the audit trail, one entry per rule.
    """
    decision: str
    checks: list = field(default_factory=list)
    repair: object = None
    reason: str = ""

    def counts(self):
        out = {PASS: 0, FAIL: 0, UNKNOWN: 0}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out

    def failures(self):
        return [c for c in self.checks if c.status == FAIL]

    def to_dict(self):
        return {"decision": self.decision, "reason": self.reason,
                "repair": self.repair, "counts": self.counts(),
                "checks": [{"rule": c.rule, "target": c.target,
                            "status": c.status, "detail": c.detail,
                            "provenance": c.provenance}
                           for c in self.checks]}


def enabled(scope=None):
    """Whether the verifier is switched on for this scope.

    ``REBAR_VERIFIER=1`` is the master switch; ``REBAR_VERIFIER_ARGS`` and
    ``REBAR_VERIFIER_ANSWER`` (or ``scope="args"`` / ``"answer"``) turn one
    front off for a paired ablation.  Default 0: opt-in only.
    """
    if os.environ.get("REBAR_VERIFIER", "0").strip().lower() not in ("1", "true", "on", "yes"):
        return False
    if scope:
        key = "REBAR_VERIFIER_%s" % scope.upper()
        if os.environ.get(key, "1").strip().lower() in ("0", "false", "off", "no"):
            return False
    return True


def repair_enabled():
    return os.environ.get("REBAR_VERIFIER_REPAIR", "1").strip().lower() not in (
        "0", "false", "off", "no")


def abstain_enabled():
    return os.environ.get("REBAR_VERIFIER_ABSTAIN", "0").strip().lower() in (
        "1", "true", "on", "yes")


def trace(record, path=None):
    """Append one JSONL provenance record when a trace path is configured."""
    path = path or os.environ.get("REBAR_VERIFIER_TRACE")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:
        _fell_back()
        pass


# ------------------------------------------------------------ shared atoms

# a number not glued to a word and not the integer part of a decimal:
# "12." at a sentence end is 12, while the "5" of "5.6" is not a separate 5
_NUM_RE = re.compile(
    r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)(?!\.\d)")

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}
_MONTHS.update({m[:3]: v for m, v in list(_MONTHS.items())})

_NAME = r"(?:%s)\.?" % "|".join(sorted(_MONTHS, key=len, reverse=True))

_DATE_RXS = [
    (re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b"), "mdy"),
    (re.compile(r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b" % _NAME, re.I), "mdny"),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(%s),?\s+(\d{4})\b" % _NAME, re.I), "dmny"),
]


def _mkdate(a, b, c, order):
    try:
        if order == "ymd":
            return date(int(a), int(b), int(c))
        if order == "mdy":
            return date(int(c), int(a), int(b))
        if order == "mdny":
            return date(int(c), _MONTHS[str(a).lower().rstrip(".")], int(b))
        return date(int(c), _MONTHS[str(b).lower().rstrip(".")], int(a))
    except (ValueError, KeyError, TypeError):
        return None


def date_spans(text):
    """(start, end, date) for every parseable date written in text."""
    out = []
    for rx, order in _DATE_RXS:
        for m in rx.finditer(str(text)):
            d = _mkdate(*m.groups(), order=order)
            if d is not None:
                out.append((m.start(), m.end(), d))
    out.sort()
    # keep the leftmost non-overlapping parse
    kept, end = [], -1
    for s, e, d in out:
        if s >= end:
            kept.append((s, e, d))
            end = e
    return kept


def dates(text):
    return [d for _, _, d in date_spans(text)]


def strip_dates(text):
    """Text with date spans masked, so their year/day digits are not numbers."""
    text = str(text)
    out, pos = [], 0
    for s, e, _d in date_spans(text):
        out.append(text[pos:s])
        out.append(" " * (e - s))
        pos = e
    out.append(text[pos:])
    return "".join(out)


def numbers(text):
    """(raw, float) for every numeric token outside a date span."""
    out = []
    for m in _NUM_RE.finditer(strip_dates(text)):
        raw = m.group(0)
        try:
            out.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            pass
    return out


def _r(x):
    """A float rounded for set membership (no float noise in comparisons)."""
    return round(float(x), 6)


def _close(a, b):
    return abs(float(a) - float(b)) <= max(1e-6, 1e-6 * abs(float(b)))


def _fmt_num(x):
    x = float(x)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else (
        ("%.6f" % x).rstrip("0").rstrip("."))


_STOP = set("""the a an of for with given and to in is are that this from on or
be by as at it using use can you me my your please what which who when where
how many much did do does have has had was were i we they he she about into
over under between during after before ago days day week month year total
difference average sum number count""".split())


def _stems(text):
    """Crude content stems: lowercase words, plural folded, stop words out."""
    out = []
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        if len(w) < 3 or w in _STOP:
            continue
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("es") and len(w) > 4:
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        if w not in out:
            out.append(w)
    return out


# ------------------------------------------------------ argument validation

def _decl_types(decl):
    t = decl.get("type")
    if t is None:
        return [None]
    return list(t) if isinstance(t, list) else [t]


def _type_ok(value, t):
    if t is None or t == "any":
        return True
    if t == "null":
        return value is None
    if value is None:
        return False
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t in ("number", "float"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "string":
        return isinstance(value, str)
    if t == "array":
        return isinstance(value, list)
    if t in ("object", "dict"):
        return isinstance(value, dict)
    if t == "tuple":
        return isinstance(value, (list, tuple))
    return True


def _coerce(value, t):
    """(value, changed) - only conversions that lose nothing."""
    if t == "integer":
        if isinstance(value, float) and value.is_integer():
            return int(value), True
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
            return int(value.strip()), True
    elif t in ("number", "float"):
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value), True
        if isinstance(value, str) and re.fullmatch(
                r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", value.strip()):
            return float(value.strip()), True
    elif t == "boolean":
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true", True
        if isinstance(value, int) and not isinstance(value, bool) and value in (0, 1):
            return bool(value), True
    elif t == "string":
        if isinstance(value, bool):
            return ("true" if value else "false"), True
        if isinstance(value, (int, float)):
            return _fmt_num(value), True
    elif t == "array" and isinstance(value, (str, int, float, bool)):
        return [value], True
    return value, False


def _check_format(value, fmt, name):
    if not isinstance(value, str):
        return value, False, None
    s = value.strip()
    if fmt in ("date", "date-time"):
        spans = date_spans(s)
        if len(spans) == 1 and spans[0][0] == 0 and spans[0][1] == len(s):
            iso = spans[0][2].isoformat()
            return (iso, iso != s, None) if iso != s else (s, False, None)
        # a time may follow the date in a date-time format
        if fmt == "date-time":
            m = re.fullmatch(r"(.+?)[ T]\d{1,2}:\d{2}(:\d{2})?", s)
            if m:
                spans = date_spans(m.group(1))
                if len(spans) == 1:
                    iso = spans[0][2].isoformat() + s[len(m.group(1)):]
                    return iso, iso != s, None
        return value, False, "not a parseable %s" % fmt
    if fmt == "email":
        ok = re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s) is not None
        return value, False, None if ok else "not an email address"
    if fmt in ("uri", "url"):
        ok = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://\S+$", s) is not None
        return value, False, None if ok else "not a URI"
    if fmt == "uuid":
        ok = re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", s) is not None
        return value, False, None if ok else "not a UUID"
    return value, False, None


def _date_hinted(name, decl):
    hint = ("%s %s" % (name, decl.get("description") or "")).lower()
    return "date" in hint or "day" in hint or decl.get("format") == "date"


_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*([a-zA-Zµ°][\w°/²³. -]{0,12})\s*$")


def _check_value(path, value, decl, checks, depth=0):
    """Validate one value against its declaration.

    Returns (value, changed): the value with any deterministic repair
    applied.  Failures are appended to ``checks``; the caller decides the
    verdict from them and from whether the returned value differs.
    """
    if not isinstance(decl, dict) or depth > 8:
        return value, False
    changed = False
    types = _decl_types(decl)
    # a declared unit on a numeric field: "5 km" is the number 5 when the
    # schema's own description names km; an undeclared unit is not stripped
    if (value is not None and types and types[0] in ("integer", "number", "float")
            and isinstance(value, str)):
        m = _UNIT_RE.match(value)
        if m:
            unit = m.group(2).strip().lower()
            if unit and unit in (decl.get("description") or "").lower():
                num = float(m.group(1).replace(",", ""))
                value = (int(num) if types[0] == "integer" and num.is_integer()
                         else num)
                checks.append(Check("unit", path, FAIL,
                                    "stripped declared unit %r" % unit,
                                    "description"))
                changed = True
    # type (a union passes when any member does)
    if value is not None and not any(_type_ok(value, t) for t in types):
        fixed = None
        for t in types:
            cand, ok = _coerce(value, t)
            if ok:
                fixed = (cand, t)
                break
        if fixed is not None:
            checks.append(Check("type", path, FAIL,
                                "%s bound as %s; repaired to %s"
                                % (path, type(value).__name__, fixed[1]),
                                "schema"))
            value, changed = fixed[0], True
        else:
            checks.append(Check("type", path, FAIL,
                                "expected %s, got %s"
                                % ("/".join(str(t) for t in types),
                                   type(value).__name__), "schema"))
            return value, changed
    else:
        checks.append(Check("type", path, PASS, "", "schema"))
    if value is None:
        enum = decl.get("enum")
        if "null" not in types and None not in (enum or [None]):
            checks.append(Check("type", path, FAIL, "null is not allowed",
                                "schema"))
        elif enum and None not in enum:
            checks.append(Check("enum", path, FAIL,
                                "null is not one of %s" % (enum[:6],), "schema"))
        return value, changed

    # enum / const
    enum = decl.get("enum")
    if enum:
        if value in enum:
            checks.append(Check("enum", path, PASS, "", "schema"))
        elif isinstance(value, str):
            hits = [e for e in enum
                    if str(e).strip().lower() == value.strip().lower()]
            if len(hits) == 1:
                checks.append(Check("enum", path, FAIL,
                                    "%r is not an enum value; repaired to %r"
                                    % (value, hits[0]), "schema"))
                value, changed = hits[0], True
            else:
                checks.append(Check("enum", path, FAIL,
                                    "%r is not one of %s%s"
                                    % (value, enum[:6],
                                       " (ambiguous near miss)" if hits else ""),
                                    "schema"))
        else:
            checks.append(Check("enum", path, FAIL,
                                "%r is not one of %s" % (value, enum[:6]),
                                "schema"))
    if "const" in decl and value != decl["const"]:
        checks.append(Check("const", path, FAIL,
                            "expected constant %r" % (decl["const"],), "schema"))

    # format and date hint
    fmt = decl.get("format")
    v2, ch, why = _check_format(value, fmt, path) if fmt else (value, False, None)
    if fmt and why:
        checks.append(Check("format", path, FAIL, why, "schema"))
    if ch:
        checks.append(Check("format", path, FAIL,
                            "normalized %r to %r" % (value, v2), "schema"))
        value, changed = v2, True
    elif fmt and not why:
        checks.append(Check("format", path, PASS, "", "schema"))
    if not fmt and isinstance(value, str) and _date_hinted(path, decl):
        # A name/description hint is not a format declaration: the source's
        # own spelling ("08-16-2022") may be the expected one, so a
        # parseable date passes unchanged and only an explicit format is
        # normalized.
        spans = date_spans(value)
        if len(spans) == 1 and spans[0][0] == 0 and spans[0][1] == len(value.strip()):
            checks.append(Check("date", path, PASS, "parseable date",
                                "description"))
        elif spans:
            checks.append(Check("date", path, UNKNOWN,
                                "several dates in one value", "description"))
        else:
            checks.append(Check("date", path, UNKNOWN,
                                "not parseable as a date", "description"))

    # unit on a numeric field that the description does not declare
    if types[0] in ("integer", "number", "float") and isinstance(value, str):
        m = _UNIT_RE.match(value)
        if m and m.group(2).strip():
            checks.append(Check("unit", path, UNKNOWN,
                                "unit %r is not declared" % m.group(2).strip(),
                                "description"))

    # bounds
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in decl and value < decl["minimum"]:
            checks.append(Check("minimum", path, FAIL,
                                "%s < %s" % (value, decl["minimum"]), "schema"))
        if "maximum" in decl and value > decl["maximum"]:
            checks.append(Check("maximum", path, FAIL,
                                "%s > %s" % (value, decl["maximum"]), "schema"))
    if isinstance(value, str):
        if "minLength" in decl and len(value) < decl["minLength"]:
            checks.append(Check("minLength", path, FAIL, "", "schema"))
        if "maxLength" in decl and len(value) > decl["maxLength"]:
            checks.append(Check("maxLength", path, FAIL, "", "schema"))
        if decl.get("pattern"):
            try:
                ok = re.search(decl["pattern"], value) is not None
            except re.error:
                ok = True
            if not ok:
                checks.append(Check("pattern", path, FAIL,
                                    "does not match %r" % decl["pattern"],
                                    "schema"))

    # containers, recursively
    if isinstance(value, list):
        item_decl = decl.get("items") if isinstance(decl.get("items"), dict) else {}
        new = []
        any_changed = False
        for i, item in enumerate(value):
            v2, ch = _check_value("%s[%d]" % (path, i), item, item_decl,
                                  checks, depth + 1)
            new.append(v2)
            any_changed = any_changed or ch
        if any_changed:
            value, changed = new, True
        if "minItems" in decl and len(value) < decl["minItems"]:
            checks.append(Check("minItems", path, FAIL, "", "schema"))
        if "maxItems" in decl and len(value) > decl["maxItems"]:
            checks.append(Check("maxItems", path, FAIL, "", "schema"))
    elif isinstance(value, dict):
        sub = decl.get("properties") or {}
        req = decl.get("required") or []
        for r in req:
            if r not in value or value[r] is None:
                checks.append(Check("required", "%s.%s" % (path, r), FAIL,
                                    "required property absent", "schema"))
        if decl.get("additionalProperties") is False:
            for k in value:
                if k not in sub:
                    checks.append(Check("unknown", "%s.%s" % (path, k), FAIL,
                                        "not declared", "schema"))
        new = dict(value)
        any_changed = False
        for k, v in value.items():
            if k in sub:
                v2, ch = _check_value("%s.%s" % (path, k), v, sub[k],
                                      checks, depth + 1)
                new[k] = v2
                any_changed = any_changed or ch
        if any_changed:
            value, changed = new, True
    return value, changed


def verify_arguments(parameters, args, *, name=None):
    """Validate a bound argument record against a function's JSON Schema.

    Returns a :class:`Verdict`; ``repair`` is the corrected argument dict
    when every failure has a deterministic correction, else None.
    """
    parameters = parameters if isinstance(parameters, dict) else {}
    props = parameters.get("properties") or {}
    required = list(parameters.get("required") or [])
    args = dict(args or {})
    checks = []
    repaired = {}
    for r in required:
        if r not in args or args[r] is None:
            checks.append(Check("required", r, FAIL,
                                "required argument absent", "schema"))
        else:
            checks.append(Check("required", r, PASS, "", "schema"))
    for k in args:
        if k not in props:
            checks.append(Check("unknown", k, FAIL,
                                "argument is not declared by the schema",
                                "schema"))
    for k in list(args):
        decl = props.get(k)
        if not isinstance(decl, dict):
            continue
        v2, changed = _check_value(k, args[k], decl, checks)
        if changed:
            repaired[k] = v2
    decision = ACCEPT
    reason = ""
    if any(c.status == FAIL for c in checks):
        # a missing required value is a question, not an invalidity we can fix
        missing = [c for c in checks
                   if c.rule == "required" and c.status == FAIL]
        others = [c for c in checks
                  if c.status == FAIL and c not in missing]
        if missing and not others:
            decision, reason = ASK, "required value absent"
        else:
            decision = REJECT
            reason = others[0].detail if others else "invalid"
    elif any(c.status == UNKNOWN for c in checks):
        decision, reason = ASK, "undecidable"
    repair = None
    if repaired or any(c.rule == "unknown" and c.status == FAIL for c in checks):
        repair = dict(args)
        repair.update(repaired)
        # an undeclared argument has no place in a corrected call
        for k in list(repair):
            if k not in props:
                repair.pop(k)
    return Verdict(decision, checks, repair=repair, reason=reason)


# -------------------------------------------------------- answer validation

_OP_CUES = (
    ("days_between", re.compile(
        r"\bhow many days (?:between|from|since|apart)\b|\bdays between\b"
        r"|\bhow long (?:between|from)\b", re.I)),
    ("days_ago", re.compile(
        r"\bhow many days ago\b|\bdays since\b|\bhow long ago\b"
        r"|\bhow many days (?:have|has) (?:passed|elapsed)\b", re.I)),
    ("diff", re.compile(
        r"\bhow many (?:more|fewer|less)\b|\bdifference\b|\bnet\b"
        r"|\bremaining\b|\bleft over\b|\bhow much (?:more|less)\b", re.I)),
    ("avg", re.compile(r"\baverage\b|\bon average\b|\bmean\b", re.I)),
    ("sum", re.compile(
        r"\btotal\b|\bin all\b|\baltogether\b|\bcombined\b|\bsum\b"
        r"|\boverall\b|\bhow much did\b", re.I)),
    ("ratio", re.compile(r"\bratio\b|\bfraction\b|\bwhat percent\b"
                         r"|\bpercentage\b", re.I)),
    ("product", re.compile(r"\bproduct\b|\bmultiplied\b|\btimes as many\b",
                           re.I)),
)

_COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b|\bcount of\b", re.I)

_POLAR = re.compile(
    r"^(?:yes|no|none|unknown|n/?a|not (?:mentioned|stated|specified)"
    r"|no information|i (?:don't|do not) know|cannot (?:say|tell|answer)"
    r"|can't (?:say|tell|answer)|there is no\b.*)$", re.I)


def asked_op(question):
    """The arithmetic the question asks for, or None."""
    for name, rx in _OP_CUES:
        if rx.search(str(question or "")):
            return name
    return None


def _parse_question_date(raw):
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        return raw.date()
    spans = date_spans(str(raw or ""))
    return spans[0][2] if spans else None


def _relevant(evidence, stems):
    """Evidence lines that mention any of the question's content stems."""
    if not stems:
        return []
    out = []
    for line in evidence:
        low = str(line).lower()
        if any(s in low for s in stems):
            out.append(str(line))
    return out


def _derived(nums, cap=80):
    """value -> operand expression for one arithmetic step over nums."""
    vals = sorted({_r(n) for n in nums})[:cap]
    out = {}
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            for name, v in (("sum", a + b), ("diff", a - b), ("diff", b - a),
                            ("product", a * b)):
                out.setdefault(_r(v), "%s %s %s" % (
                    _fmt_num(a), {"sum": "+", "diff": "-",
                                  "product": "*"}[name], _fmt_num(b)))
            if b:
                out.setdefault(_r(a / b), "%s / %s" % (_fmt_num(a), _fmt_num(b)))
            if a:
                out.setdefault(_r(b / a), "%s / %s" % (_fmt_num(b), _fmt_num(a)))
    return out


def _op_candidates(op, nums, ds, qdate, answer=None):
    """{value: provenance} for the asked operation over the relevant values.

    The answer is never one of its own operands.  For a difference, an answer
    equal to an operand is checked against the distances from that operand to
    the others (so "7" against 7 and 4 is checked as |7-4|); for sum-like
    operations the operands are all relevant values and a stated answer is
    not repaired (see verify_answer).
    """
    out = {}
    vals = sorted({_r(n) for n in nums})
    a = _r(answer) if answer is not None else None
    if op == "diff":
        if a is not None and a in vals:
            for b in vals:
                if b != a:
                    out.setdefault(_r(abs(a - b)),
                                   "|%s - %s|" % (_fmt_num(a), _fmt_num(b)))
        else:
            for i, x in enumerate(vals):
                for y in vals[i + 1:]:
                    out.setdefault(_r(abs(x - y)),
                                   "|%s - %s|" % (_fmt_num(x), _fmt_num(y)))
    elif op == "sum" and vals:
        out[_r(sum(vals))] = "sum of %s" % ", ".join(_fmt_num(v) for v in vals[:8])
    elif op == "avg" and vals:
        out[_r(sum(vals) / len(vals))] = "mean of %d values" % len(vals)
    elif op == "product" and vals:
        p = 1.0
        for v in vals:
            p *= v
        out[_r(p)] = "product of %d values" % len(vals)
    elif op == "ratio":
        for i, x in enumerate(vals):
            for y in vals[i + 1:]:
                if y:
                    out.setdefault(_r(x / y), "%s / %s" % (_fmt_num(x), _fmt_num(y)))
    elif op == "days_ago" and qdate:
        for d in ds:
            out.setdefault(_r(abs((qdate - d).days)),
                           "%s days from %s to %s"
                           % (abs((qdate - d).days), d.isoformat(),
                              qdate.isoformat()))
    elif op == "days_between":
        for i, x in enumerate(ds):
            for y in ds[i + 1:]:
                out.setdefault(_r(abs((y - x).days)),
                               "%d days between %s and %s"
                               % (abs((y - x).days), x.isoformat(),
                                  y.isoformat()))
    return out


def _repair_shape(op, answer, nums, ds, answer_text):
    """Whether a unique arithmetic candidate is forced enough to rewrite.

    Several numbers can be "relevant" without being operands, so a unique
    candidate is not by itself a decision.  Decidable shapes:
    ``diff`` where the answer is one operand and exactly one other distinct
    number exists; ``days_ago`` with exactly one relevant date;
    ``days_between`` with exactly two.  The answer must also be a plain
    number (no unit word that would make the rewritten magnitude wrong).
    """
    rest = re.sub(r"\b(?:days?|day)\b", "", str(answer_text), flags=re.I)
    if not re.fullmatch(r"\s*[+-]?[\d,.]+\s*", rest):
        return False
    vals = {_r(n) for n in nums}
    if op == "diff":
        return _r(answer) in vals and len(vals) == 2
    if op == "days_ago":
        return len(set(ds)) == 1
    if op == "days_between":
        return len(set(ds)) == 2
    return False


def _surface_date(text, d):
    """How date d is written in text (the source's own format), else ISO."""
    for s, e, dd in date_spans(text):
        if dd == d:
            return str(text)[s:e]
    return d.isoformat()


def _stated_counts(text, stems):
    """[(n, phrase)] for counts the evidence states next to the subject.

    "3 apples" is a count of apples; a bare mention is not, because one
    mention can stand for many items.  Only an adjacent number counts.
    """
    out = []
    if not stems:
        return out
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    for i, w in enumerate(words):
        base = w[:-1] if w.endswith("s") and len(w) > 3 else w
        # stem folding is deliberately crude, so match on shared prefixes:
        # "apples"/"apple"/"appl" are the same subject
        if not any(len(st) >= 3 and (w.startswith(st) or base.startswith(st)
                                    or st.startswith(w))
                   for st in stems):
            continue
        for j in (i - 1, i + 1):
            if not 0 <= j < len(words):
                continue
            try:
                n = float(words[j].replace(",", ""))
            except ValueError:
                continue
            out.append((n, " ".join(words[max(0, i - 1):i + 2])))
            break
    return out


def verify_answer(question, answer, evidence, *, question_date=None):
    """Validate one answer against the evidence and the question's shape.

    Decidable rules only: grounding (a number/date must be stated or an
    arithmetic result of stated operands), arithmetic (recompute the asked
    operation from the relevant evidence values), counts (against a count the
    evidence states) and date consistency.  The verdict never invents an
    answer; ``repair`` is set only when the operands are forced and the one
    computed candidate differs from the answer as given.
    """
    question = str(question or "")
    answer = "" if answer is None else str(answer)
    evidence = [str(e) for e in (evidence or []) if str(e).strip()]
    ev_text = "\n".join(evidence)
    checks = []
    if not answer.strip():
        return Verdict(ASK, [Check("answer", "-", FAIL, "empty answer",
                                   "answer")], reason="empty answer")
    if not evidence:
        return Verdict(ASK, [Check("evidence", "-", UNKNOWN,
                                   "no evidence supplied", "evidence")],
                       reason="no evidence")
    if _POLAR.match(answer.strip()):
        return Verdict(ACCEPT, [Check("shape", "-", PASS, "refusal/short form",
                                      "answer")])

    qdate = _parse_question_date(question_date)
    ans_nums = numbers(answer)
    ans_dates = dates(answer)
    ev_nums = [x for _, x in numbers(ev_text)]
    ev_dates = dates(ev_text)
    stems = _stems(question)
    rel = _relevant(evidence, stems) or evidence
    rel_nums = [x for line in rel for _, x in numbers(line)]
    rel_dates = [d for line in rel for d in dates(line)]
    op = asked_op(question)
    repair = None

    # -- grounding: every number is stated or an arithmetic result --------
    stated = {_r(x) for x in ev_nums}
    derived = _derived(ev_nums)
    for raw, x in ans_nums:
        if _r(x) in stated:
            checks.append(Check("grounding", raw, PASS,
                                "stated in evidence", "evidence"))
        elif _r(x) in derived:
            checks.append(Check("grounding", raw, PASS,
                                "derived: %s" % derived[_r(x)], "arithmetic"))
        else:
            checks.append(Check("grounding", raw, FAIL,
                                "%s is neither stated nor an arithmetic "
                                "result of stated values" % raw, "evidence"))

    # -- operand/arithmetic: recompute the asked operation ----------------
    if op and ans_nums:
        val = ans_nums[0][1]
        cand = _op_candidates(op, rel_nums, rel_dates, qdate, answer=val)
        hit = [v for v in cand if _close(val, v)]
        if hit:
            checks.append(Check("arithmetic", op, PASS,
                                "matches %s" % cand[hit[0]], "arithmetic"))
        elif cand:
            checks.append(Check("arithmetic", op, FAIL,
                                "answer %s matches none of %d candidates"
                                % (_fmt_num(val), len(cand)), "arithmetic"))
        else:
            checks.append(Check("arithmetic", op, UNKNOWN,
                                "no candidate computed from evidence",
                                "arithmetic"))
        # A repair is only decidable when the operands are forced, not when
        # the operation is merely plausible: a difference whose answer is one
        # of exactly two relevant operands, or a dated question with exactly
        # one/two relevant dates.  Sums over "all relevant numbers" are not
        # decidable (which numbers are operands is the extraction's job),
        # so they are checked but never rewritten.
        if len(cand) == 1 and not hit and _repair_shape(op, val, rel_nums,
                                                       rel_dates, answer):
            only = next(iter(cand))
            repair = _fmt_num(only)
            checks.append(Check("repair", op, PASS,
                                "deterministic candidate %s" % _fmt_num(only),
                                "arithmetic"))

    # -- count: an answer cannot exceed the mentions in the evidence ------
    if _COUNT_Q.search(question) and ans_nums and op is None:
        val = ans_nums[0][1]
        stated_counts = _stated_counts(ev_text, stems)
        vals = sorted({_r(n) for n, _ in stated_counts})
        if any(_close(val, x) for x in vals):
            checks.append(Check("count", _fmt_num(val), PASS,
                                "stated in evidence", "evidence"))
        elif len(vals) == 1:
            only = vals[0]
            checks.append(Check("count", _fmt_num(val), FAIL,
                                "answer %s != stated count %s (%s)"
                                % (_fmt_num(val), _fmt_num(only),
                                   stated_counts[0][1]), "evidence"))
        elif vals:
            checks.append(Check("count", _fmt_num(val), FAIL,
                                "answer %s matches none of %d stated counts"
                                % (_fmt_num(val), len(vals)), "evidence"))
        else:
            checks.append(Check("count", _fmt_num(val), UNKNOWN,
                                "no count is stated for the subject",
                                "evidence"))

    # -- dates: a date answer is stated, or follows from the question date
    for d in ans_dates:
        if d in ev_dates:
            checks.append(Check("date", d.isoformat(), PASS,
                                "stated in evidence", "evidence"))
        elif qdate and op in ("days_ago", "days_between") and ans_nums:
            checks.append(Check("date", d.isoformat(), PASS,
                                "consistent with the question date",
                                "question"))
        else:
            checks.append(Check("date", d.isoformat(), FAIL,
                                "date not stated in evidence", "evidence"))
            if len(rel_dates) == 1 and repair is None:
                repair = _surface_date("\n".join(rel), rel_dates[0])

    # -- string grounding: an answer shares something with the evidence --
    if not ans_nums and not ans_dates:
        a_stems = set(_stems(answer))
        e_stems = set(_stems(ev_text))
        shared = a_stems & e_stems
        if a_stems and not shared:
            checks.append(Check("grounding", "answer", FAIL,
                                "no content word of the answer appears in "
                                "the evidence", "evidence"))
        elif a_stems:
            checks.append(Check("grounding", "answer", PASS,
                                "%d shared stems" % len(shared), "evidence"))
        else:
            checks.append(Check("grounding", "answer", UNKNOWN,
                                "answer has no content words", "answer"))

    fails = [c for c in checks if c.status == FAIL]
    unknown = [c for c in checks if c.status == UNKNOWN]
    if fails:
        decision = REJECT
        reason = fails[0].detail
    elif unknown:
        decision, reason = ASK, unknown[0].detail
    else:
        decision, reason = ACCEPT, ""
    return Verdict(decision, checks, repair=repair, reason=reason)
