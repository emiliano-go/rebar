"""Mermaid diagrams for multi-step explanations: validate, structure, build.

An explanation that lists steps, a request/response exchange, a state machine
or dated events is easier to follow as a picture. This module is the general
half of that: it reads plain explanation text, decides whether a diagram would
add anything, and writes one in a small, validated Mermaid subset.

Four families are supported, one per shape an explanation actually takes:

  flowchart   ordered steps; a conditional step becomes a decision node
  sequence    messages between participants ("client asks server ...")
  state       transitions ("pending becomes running on claim")
  timeline    dated events, in date order

The contract is the one the archive diagram handler already keeps: never
invent structure. A diagram is built only from items the text attests; when
the text has no structure the answer is no diagram, not an empty one.

``validate`` is a syntax check for the subset this module writes (and a bit
more, so a model-proposed diagram can be judged before it is shown). It is
deliberately independent of the builder: a candidate from a model is checked
by the same rules as one from a template, and a failed candidate can be
repaired with the reported errors as feedback.

``assist`` is the entry point a caller uses::

    out = assist(answer_text, question)
    if out["attached"]:
        answer_text = attach(answer_text, out)

``mode="model-assisted"`` accepts a ``generator(text, errors)`` callable that
returns a Mermaid candidate; the candidate is validated and, when invalid,
regenerated with the errors up to ``max_repairs`` times. A candidate that never
validates falls back to the deterministic diagram and is recorded as a failure,
so a model can improve the picture but can never make the answer worse.
"""
from core_py.loud import fell_back as _fell_back
import ast
import re
import time

#: Diagram families, in the order structure() prefers them when the text
#: attests more than one shape and the question names none.
KINDS = ("flowchart", "sequence", "state", "timeline")

_HEADERS = (
    ("flowchart", re.compile(r"^(?:flowchart|graph)\s+(?:TD|TB|BT|LR|RL)$")),
    ("sequence", re.compile(r"^sequenceDiagram$")),
    ("timeline", re.compile(r"^timeline$")),
    ("state", re.compile(r"^stateDiagram(?:-v2)?$")),
)

_FLOW_ID = r"[A-Za-z][\w-]*"
_FLOW_EDGE = re.compile(
    r"^(.+?)\s*(-->|---|==>|-\.->|--x|--o)\s*(?:\|([^|]*)\|\s*)?(.+)$")
_FLOW_EDGE_LABEL = re.compile(r"^(.+?)\s*--\s*([^>|]+?)\s*-->\s*(.+)$")
_FLOW_DIRECTIVE = re.compile(
    r"^(?:subgraph\s+.+|end|direction\s+(?:TD|TB|BT|LR|RL)|"
    r"classDef\s+.+|class\s+.+|style\s+.+|linkStyle\s+.+|click\s+.+)$")

_SEQ_ARROWS = ("<<-->>", "<<->>", "-->>", "->>", "-->", "->", "--x", "--o",
               "-)", "--)")
_SEQ_MSG = re.compile(
    r"^([\w.-]+)\s*(%s)\s*([\w.-]+)\s*:\s*(.+)$"
    % "|".join(re.escape(a) for a in sorted(_SEQ_ARROWS, key=len,
                                           reverse=True)))
_SEQ_OPEN = re.compile(r"^(?:loop|alt|opt|par|critical|break|rect|box)\b")
_SEQ_ACTOR = re.compile(r"^(?:participant|actor)\s+([\w.-]+)"
                        r"(?:\s+as\s+(.+))?$")
_SEQ_NOTE = re.compile(
    r"^note\s+(?:over|left of|right of)\s+[\w.-]+(?:\s*,\s*[\w.-]+)?\s*:\s*.+$",
    re.I)
_SEQ_SIMPLE = re.compile(r"^(?:autonumber|title\s+.+|activate\s+[\w.-]+|"
                         r"deactivate\s+[\w.-]+|else(?:\s+.*)?|and(?:\s+.*)?|"
                         r"option\s+.*)$")

_STATE_TRANS = re.compile(
    r"^(\[\*\]|[\w.-]+)\s*-->\s*(\[\*\]|[\w.-]+)\s*(?::\s*(.+))?$")
_STATE_DECL = re.compile(r'^state\s+(?:"([^"]+)"\s+as\s+)?([\w.-]+)'
                        r'(\s*\{)?$')
_STATE_NOTE = re.compile(r"^note\s+(?:left of|right of|over)\s+[\w.*-]+"
                        r"\s*:\s*.+$", re.I)
_STATE_SIMPLE = re.compile(
    r"^(?:direction\s+(?:LR|RL|TB|BT)|classDef\s+.+|class\s+.+|"
    r"hide empty description|scale\s+\d+)$")

_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
    r"\d{1,2}(?:,?\s+\d{4})?|\d{1,2}\s+"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)"
    # a date inside an ISO timestamp ("2026-11-03T10:15") is still a date,
    # but "2026-11-03x" is not one
    r"(?=$|[^\w]|T\d{1,2}:\d{2})", re.I)

_STEP_LINE = re.compile(r"^\s*(?:(\d{1,2})[.)]|[-*\u2022])\s+(\S.*)$", re.M)
_SEQ_CUE = re.compile(
    r"^\s*(?:first|firstly|then|next|after that|afterwards|finally|lastly|"
    r"subsequently|once|when|otherwise|else|on failure|if not|"
    r"step\s+\d+)\b", re.I)

_SEQ_VERB = (r"(?:sends?|posts?|requests?|calls?|invokes?|asks?|tells?|"
             r"returns?|responds?|replies?|forwards?|delivers?|writes?|"
             r"reads?|publishes?|consumes?|authenticates?|redirects?|"
             r"grants?|validates?|stores?|fetches?|queries?|notifies?)")
_SEQ_SENT = re.compile(
    r"\b(?:the\s+)?([a-z][\w.-]*(?:\s+[a-z][\w.-]*)?)\s+(%s)\b"
    r"([^.!?]*)"
    % _SEQ_VERB, re.I)
_SEQ_TARGET = re.compile(
    r"\b(?:to|from|back\s+to|for)\s+(?:the\s+)?"
    r"([a-z][\w.-]*(?:\s+[a-z][\w.-]*)?)", re.I)
_REPLY_VERB = re.compile(r"^(?:returns?|responds?|replies?|grants?)$", re.I)
_TARGET_STOP = {"the", "with", "and", "for", "to", "from", "in", "on", "at",
                "by", "of", "that", "this", "a", "an"}
_DIRECT_VERB = re.compile(r"^(?:calls?|invokes?|asks?|tells?|notifies?|"
                         r"queries?)$", re.I)

_STATE_FROM = re.compile(
    r"\b(?:from|starts?\s+(?:as|in)|begins?\s+(?:as|in)|"
    r"initial(?:ly)?(?:\s+is)?)\s+([a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})",
    re.I)
_STATE_TO = re.compile(
    r"\b(?:becomes|moves?\s+to|transitions?\s+to|changes?\s+to|enters|"
    r"goes\s+to|lands\s+in|ends?\s+(?:as|in)|turns\s+into)\s+"
    r"([a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})", re.I)
_STATE_EVENT = re.compile(
    r"\b(on|after|when|once|if)\s+([\w\s-]{2,40}?)(?:,|:|\s+it\b|\s+the\b)",
    re.I)
_STATE_STOP = {
    "the", "a", "an", "it", "its", "this", "that", "then", "and", "or",
    "to", "from", "in", "of", "for", "on", "as", "is", "are", "was", "were",
    "be", "been", "job", "state", "status", "value", "record", "item",
    "when", "after", "before", "once", "while", "during", "upon", "if",
    "by", "with", "into", "at",
}
_STATE_ARROW = re.compile(r"^\s*([\w.-]+)\s*(?:->|-->|=>)\s*([\w.-]+)"
                          r"\s*(?::\s*(.+))?$", re.M)

_EXPLAIN_Q = re.compile(
    r"\b(?:explain|how|why|process|steps?|walk|flow|sequence|state|timeline|"
    r"lifecycle|works?|pipeline|describe|diagram|flowchart|mermaid|chart|"
    r"visuali[sz]e)\b", re.I)

_BRANCH_RE = re.compile(
    r"\b(?:if|unless|on failure|fails?|error|timeout|rejected)\b", re.I)
_ALT_RE = re.compile(r"\b(?:otherwise|else|on failure|if not|fallback|"
                     r"retry|retries)\b", re.I)


def _err(errors, line, message):
    errors.append({"line": line, "message": message})


def _content_lines(source):
    return [(i + 1, ln.rstrip())
            for i, ln in enumerate(str(source or "").splitlines())
            if ln.strip() and not ln.strip().startswith("%%")]


def _kind_of(source):
    rows = _content_lines(source)
    if not rows:
        return None, rows
    head = rows[0][1].strip()
    for kind, rx in _HEADERS:
        if rx.match(head):
            return kind, rows
    return None, rows


def _quotes_balanced(s):
    quote = None
    for ch in s:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
    return quote is None


def _brackets_balanced(s):
    stack, quote = [], None
    close = {"]": "[", ")": "(", "}": "{"}
    for ch in s:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[({":
            stack.append(ch)
        elif ch in "])}":
            if not stack or stack[-1] != close[ch]:
                return False
            stack.pop()
    return not stack and quote is None


def _shape_ok(rest):
    """The node shape at ``rest`` is well formed and fully closed."""
    pairs = (("[[", "]]"), ("((", "))"), ("([", "])"), ("[(", ")]"),
             ("{{", "}}"), ("[", "]"), ("(", ")"), ("{", "}"), (">", "]"))
    for opener, closer in pairs:
        if rest.startswith(opener):
            if not rest.endswith(closer) or len(rest) <= len(opener) + len(closer):
                return False
            inner = rest[len(opener):-len(closer)]
            return _brackets_balanced(inner) and _quotes_balanced(inner)
    return False


def _endpoint(tok):
    """A flowchart endpoint: a node id, optionally followed by one shape."""
    m = re.match(r"^(%s)\s*(.*)$" % _FLOW_ID, (tok or "").strip())
    if not m:
        return False
    rest = m.group(2).strip()
    return not rest or _shape_ok(rest)


def _flow_statement(s):
    m = _FLOW_EDGE_LABEL.match(s)
    if m:
        return _endpoint(m.group(1)) and _endpoint(m.group(3))
    m = _FLOW_EDGE.match(s)
    if m:
        return _endpoint(m.group(1)) and _endpoint(m.group(4))
    return _endpoint(s)


def _validate_flow(rows, errors):
    depth = 0
    for n, line in rows[1:]:
        s = line.strip()
        if _FLOW_DIRECTIVE.match(s):
            if s.startswith("subgraph"):
                depth += 1
            elif s == "end":
                depth -= 1
                if depth < 0:
                    _err(errors, n, "end without subgraph")
                    depth = 0
            continue
        if "%%{" in s:
            _err(errors, n, "an init directive is not a flowchart statement")
            continue
        if _flow_statement(s):
            continue
        _err(errors, n, "unrecognised flowchart statement: %r" % s[:60])
    if depth:
        _err(errors, rows[-1][0], "%d unclosed subgraph block(s)" % depth)


def _validate_sequence(rows, errors):
    depth = 0
    for n, line in rows[1:]:
        s = line.strip()
        m = _SEQ_MSG.match(s)
        if m:
            if ";" in m.group(4):
                _err(errors, n, "sequence message text cannot contain ';'")
            continue
        if _SEQ_ACTOR.match(s) or _SEQ_NOTE.match(s) \
                or _SEQ_SIMPLE.match(s):
            continue
        if _SEQ_OPEN.match(s):
            depth += 1
            continue
        if s == "end":
            depth -= 1
            if depth < 0:
                _err(errors, n, "end without a block")
                depth = 0
            continue
        if re.match(r"^[\w.-]+$", s):
            continue
        _err(errors, n, "unrecognised sequence statement: %r" % s[:60])
    if depth:
        _err(errors, rows[-1][0], "%d unclosed sequence block(s)" % depth)


def _validate_timeline(rows, errors):
    events = 0
    for n, line in rows[1:]:
        s = line.strip()
        if re.match(r"^(?:title\s+.+|section\s+.+)$", s, re.I):
            continue
        if ":" in s:
            period, _, event = s.partition(":")
            if not period.strip() or not event.strip():
                _err(errors, n, "timeline event needs a period and a text")
            else:
                events += 1
            first = s.index(":")
            if first + 1 < len(s) and not s[first + 1].isspace():
                _err(errors, n, "timeline separator ':' needs a space after it")
            if event.strip().startswith(":") or event.strip().endswith(":"):
                _err(errors, n,
                     "timeline event text cannot start or end with ':'")
            continue
        if len(s) <= 40 and not re.search(r"[.!?]$", s):
            continue                      # a bare period line
        _err(errors, n, "timeline line is neither a period nor 'period : event'"
             ": %r" % s[:60])
    if not events:
        _err(errors, rows[-1][0] if len(rows) > 1 else 1,
             "timeline has no events")


def _validate_state(rows, errors):
    depth = 0
    transitions = 0
    for n, line in rows[1:]:
        s = line.strip()
        m = _STATE_TRANS.match(s)
        if m:
            transitions += 1
            event = (m.group(3) or "").strip()
            if event.endswith(":") or "::" in event:
                _err(errors, n, "state transition text cannot end with ':' "
                                "or contain '::'")
            continue
        if _STATE_SIMPLE.match(s) or _STATE_NOTE.match(s):
            continue
        if s == "end note":
            continue
        m = _STATE_DECL.match(s)
        if m:
            if m.group(3):
                depth += 1
            continue
        if s == "}":
            depth -= 1
            if depth < 0:
                _err(errors, n, "} without an open state block")
                depth = 0
            continue
        if re.match(r"^[\w.-]+$", s):
            continue
        _err(errors, n, "unrecognised state statement: %r" % s[:60])
    if depth:
        _err(errors, rows[-1][0], "%d unclosed state block(s)" % depth)
    if not transitions:
        _err(errors, rows[-1][0] if len(rows) > 1 else 1,
             "state diagram has no transitions")


def validate(source):
    """Syntax-check a Mermaid candidate.

    Returns ``{"ok": bool, "kind": kind|None, "errors": [{"line", "message"}]}``.
    Only the four supported families are accepted; a different Mermaid
    diagram type is not an error of syntax but outside this contract, and is
    reported as such.
    """
    kind, rows = _kind_of(source)
    errors = []
    if not rows:
        return {"ok": False, "kind": None,
                "errors": [{"line": 1, "message": "empty diagram"}]}
    if kind is None:
        return {"ok": False, "kind": None,
                "errors": [{"line": rows[0][0],
                            "message": "unsupported diagram type: %r"
                            % rows[0][1].strip()[:60]}]}
    if len(rows) < 2:
        errors.append({"line": rows[0][0],
                       "message": "header without a body"})
    if kind == "flowchart":
        _validate_flow(rows, errors)
    elif kind == "sequence":
        _validate_sequence(rows, errors)
    elif kind == "timeline":
        _validate_timeline(rows, errors)
    else:
        _validate_state(rows, errors)
    return {"ok": not errors, "kind": kind, "errors": errors}


# ---------------------------------------------------------------- labels

def label(text, n=64):
    """A Mermaid-safe short label: one line, no fence or delimiter chars."""
    s = str(text or "")
    s = re.sub(r"```.*?```", " ", s, flags=re.S)
    s = re.sub(r"[`*_#>\[\]{}|]", " ", s)
    s = s.replace('"', "'").replace("\u201c", "'").replace("\u201d", "'")
    s = s.replace("<", "(").replace(">", ")")
    s = " ".join(s.split())
    if len(s) > n:
        cut = s[:n].rfind(" ")
        s = (s[:cut] if cut > n // 2 else s[:n]).rstrip(" ,;:-") + "..."
    return s


def _text(text, n=64):
    """A label for a slot Mermaid reads as ``... : text``.

    A semicolon separates statements and a colon at the edge of the text is
    read as another separator, so both are normalised here: the picture must
    parse for text a person actually wrote, not only for tidy text.
    """
    s = label(text, n)
    s = s.replace(";", ",")
    s = re.sub(r":\s*:", ":", s)
    return s.strip(" :")


def _title(text, fallback="Overview", n=60):
    for line in str(text or "").splitlines():
        line = line.strip()
        if line.startswith("#"):
            got = label(line.lstrip("# "), n)
            if got:
                return got
    return fallback


# ---------------------------------------------------------------- structure

def _sentences(text):
    text = re.sub(r"```.*?```", " ", str(text or ""), flags=re.S)
    text = re.sub(r"^\s*#{1,6}\s+.*$", " ", text, flags=re.M)
    parts = re.split(r"(?<=[.!?])\s+|\n\s*\n", text)
    return [" ".join(p.split()) for p in parts if len(p.split()) >= 4]


def _dedup(items):
    out, seen = [], set()
    for it in items:
        key = re.sub(r"[^a-z0-9]+", " ", it.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _steps(text):
    # one contiguous numbered list, the longest: a document can carry several
    # lists (a dispatcher, a resolution order, a fallback order) and gluing
    # them into one sequence would number steps that never followed each
    # other. Blank lines do not break a list; prose does.
    groups, cur, cur_kind = [], [], None
    for line in str(text or "").splitlines():
        m = _STEP_LINE.match(line)
        if m:
            kind = "num" if m.group(1) else "bullet"
            item = _clean(m.group(2))
            if item:
                if cur and kind != cur_kind:
                    groups.append(cur)
                    cur = []
                cur_kind = kind
                cur.append(item)
        elif not line.strip():
            continue
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    numbered = max(groups, key=len) if groups else []
    numbered = _dedup(numbered)
    if len(numbered) >= 3:
        return numbered[:12]
    cued = []
    for s in _sentences(text):
        head = s[:40]
        if _SEQ_CUE.match(head) or re.match(
                r"^(?:if|when|once|after|otherwise|else|on failure)\b",
                head, re.I):
            cued.append(_clean(s))
    cued = _dedup([s for s in cued if s])
    if len(cued) >= 3:
        return cued[:12]
    # a paragraph of clauses that each carry a sequence word
    clauses = re.split(r";\s*|\s+(?=then\b)|,\s+(?=then\b|next\b|finally\b)",
                       " ".join(_sentences(text)))
    clauses = [_clean(c) for c in clauses
               if _SEQ_CUE.match(c) or re.match(r"^then\b|^next\b|^finally\b",
                                                c.strip(), re.I)]
    return _dedup([c for c in clauses if c])[:12]


def _clean(s, n=90):
    s = re.sub(r"^[\s\d.)*\-+\u2022]+", "", str(s or ""))
    s = label(s, n)
    return s


def _sequence(text):
    msgs, parts = [], []
    for s in _sentences(text):
        for m in _SEQ_SENT.finditer(s):
            src, verb, rest = m.groups()
            src = " ".join(src.split())
            if re.match(r"^(?:a|an|and|or|it|this|that)\b", src, re.I):
                continue
            handled = False
            tm = _SEQ_TARGET.search(rest or "")
            if tm and _DIRECT_VERB.match(verb) and re.match(
                    r"^for\b", tm.group(0), re.I):
                # "queries the database for the page": for a direct verb the
                # object is the thing acted on, not the "for" phrase
                dm = re.match(r"^\s+(?:the\s+)?([a-z][\w.-]*"
                              r"(?:\s+[a-z][\w.-]*)?)", rest or "", re.I)
                if dm:
                    raw = dm.group(1).split()
                    if len(raw) > 1 and raw[1].lower() in _TARGET_STOP:
                        dst, extra = raw[0], " " + " ".join(raw[1:])
                    else:
                        dst, extra = " ".join(raw), ""
                    said = " ".join(((rest[:dm.start()] or "") + extra + " "
                                     + (rest[dm.end():] or "")).split())
                    tm, handled = None, True
            if tm:
                raw = tm.group(1).split()
                extra = ""
                if len(raw) > 1 and raw[1].lower() in _TARGET_STOP:
                    dst, extra = raw[0], " " + " ".join(raw[1:])
                else:
                    dst = " ".join(raw)
                said = " ".join(((rest[:tm.start()] or "") + extra + " "
                                 + (rest[tm.end():] or "")).split())
            elif handled:
                pass
            elif _DIRECT_VERB.match(verb):
                dm = re.match(r"^\s+(?:the\s+)?([a-z][\w.-]*"
                              r"(?:\s+[a-z][\w.-]*)?)\s*$", rest or "", re.I)
                if not dm:
                    continue
                dst = " ".join(dm.group(1).split())
                said = ""
            else:
                continue
            if src.lower() == dst.lower():
                continue
            msg = ("%s %s" % (verb.lower(), said)).strip(" ,;:-")
            for p in (src, dst):
                if p not in parts:
                    parts.append(p)
            msgs.append({"from": src, "to": dst, "msg": msg[:70],
                         "reply": bool(_REPLY_VERB.match(verb))})
    # explicit "A -> B: message" lines are already attested messages
    for m in re.finditer(r"^\s*([\w.-]+)\s*(?:->>|-->|->)\s*([\w.-]+)"
                         r"\s*:\s*(.+)$", text, re.M):
        a, b, msg = m.group(1), m.group(2), " ".join(m.group(3).split())
        for p in (a, b):
            if p not in parts:
                parts.append(p)
        msgs.append({"from": a, "to": b, "msg": msg[:70], "reply": False})
    return (msgs[:14], parts[:8]) if len(msgs) >= 3 else ([], [])


def _short_state(s):
    words = [w for w in str(s or "").strip(" ,.;:").lower().split()
             if w not in _STATE_STOP]
    return " ".join(words[:2])


def _states(text):
    """Transitions the text states, plus the state it starts in.

    A transition with no named source continues from the last state; a
    failure event that follows a success returns to the state the success
    came from, because "on failure" describes the attempt, not the state the
    success produced.
    """
    trans, seen = [], set()
    history, initial = [], None
    current, last_kind = None, ""
    for s in _sentences(text):
        tos = [(m.start(), _short_state(m.group(1)))
               for m in _STATE_TO.finditer(s)]
        froms = [(m.start(), _short_state(m.group(1)))
                 for m in _STATE_FROM.finditer(s)]
        ev = _STATE_EVENT.search(s)
        event = ("%s %s" % (ev.group(1).lower(), ev.group(2).strip())
                 if ev else "")
        if not tos and froms:
            st = froms[0][1]
            if st and st != current:
                if initial is None:
                    initial = st
                current = st
                if st not in history:
                    history.append(st)
        fail = bool(re.search(r"fail|error|timeout|reject|retry|retries|"
                              r"invalid|denied", event, re.I))
        success = bool(re.search(r"success|done|complete|accept|ok\b",
                                 event, re.I))
        for pos, to in tos:
            if not to:
                continue
            prior = [f for p, f in froms if p < pos and f]
            if prior:
                src = prior[-1]
            elif fail and last_kind != "failure" and len(history) >= 2:
                src = history[-2]
            else:
                src = current or (history[-1] if history else "")
            if src and src != to:
                key = (src, to, event)
                if key not in seen:
                    seen.add(key)
                    trans.append({"from": src, "to": to, "event": event})
            if initial is None and src:
                initial = src
            current = to
            if to not in history:
                history.append(to)
            last_kind = "failure" if fail else ("success" if success else "")
    for m in _STATE_ARROW.finditer(text):
        a, b, ev = _short_state(m.group(1)), _short_state(m.group(2)), \
            (m.group(3) or "").strip()
        if a and b and a != b and (a, b, ev) not in seen:
            seen.add((a, b, ev))
            trans.append({"from": a, "to": b, "event": ev})
    return trans[:16], initial

def _timeline_events(text):
    events = []
    for m in _DATE_RE.finditer(text):
        # "from X to Y" is one span, not two events with the same sentence
        if re.search(r"(?:to|until|through)\s*$",
                     text[max(0, m.start() - 8):m.start()], re.I):
            continue
        after = text[m.end():m.end() + 140]
        after = re.sub(r"^[T\s]?\d{1,2}:\d{2}(?::\d{2})?\s*", "", after)
        after = re.split(r"(?<=[.!?])\s|\n", after)[0]
        ev = _clean(after, 80)
        if ev:
            events.append({"when": m.group(0), "text": ev})
    return _dedup_events(events)[:12]


def _dedup_events(events):
    out, seen = [], set()
    for e in events:
        key = (e["when"].lower(), re.sub(r"\W+", " ", e["text"].lower())[:30])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


_KIND_WORDS = (
    ("timeline", re.compile(r"\btimeline\b|\bchronolog", re.I)),
    ("sequence", re.compile(r"\bsequence\b|\bmessage flow\b|\binteraction",
                            re.I)),
    ("state", re.compile(r"\bstate machine\b|\bstatus transitions?\b|"
                         r"\blifecycle\b", re.I)),
    ("flowchart", re.compile(r"\bflowchart\b|\bprocess\b|\bsteps?\b|"
                             r"\bpipeline\b", re.I)),
)


def structure(text, question=""):
    """Read an explanation into one diagram shape, or ``{"kind": None}``.

    The shape with attested structure wins; when several are attested, the
    one the question names wins, then the order state, sequence, timeline,
    flowchart. Every item is copied from the text; nothing is inferred past
    the transition the text states.
    """
    text = str(text or "")
    steps = _steps(text)
    msgs, parts = _sequence(text)
    trans, initial = _states(text)
    events = _timeline_events(text)
    counts = {"flowchart": len(steps), "sequence": len(msgs),
              "state": len(trans), "timeline": len(events)}
    named = next((k for k, rx in _KIND_WORDS if rx.search(question or "")), None)
    if named and counts.get(named, 0) >= (2 if named == "timeline" else 3):
        kind = named
    elif len(trans) >= 3 and len({t["from"] for t in trans}
                                | {t["to"] for t in trans}) >= 3:
        kind = "state"
    elif msgs:
        kind = "sequence"
    elif len(events) >= 2:
        kind = "timeline"
    elif len(steps) >= 3:
        kind = "flowchart"
    else:
        kind = None
    out = {"kind": kind, "title": _title(text), "counts": counts,
           "items": []}
    if kind == "flowchart":
        out["items"] = [{"text": s,
                         "branch": bool(_BRANCH_RE.search(s))} for s in steps]
    elif kind == "sequence":
        out["items"] = msgs
        out["participants"] = parts
    elif kind == "state":
        out["items"] = trans
        out["initial"] = initial
    elif kind == "timeline":
        out["items"] = events
    return out


def complexity(text):
    """A small, explainable score for 'is this explanation multi-step?'."""
    st = structure(text)
    score = 0
    score += min(8, 2 * len(st["items"])) if st["kind"] else 0
    score += min(4, 2 * len(_BRANCH_RE.findall(str(text or ""))))
    if len(str(text or "")) >= 400:
        score += 1
    if re.search(r"\b(?:because|therefore|so that|in order to|after|before)\b",
                 str(text or ""), re.I):
        score += 1
    return score


def useful(text, question=""):
    """The diagram kind worth attaching, or None.

    A diagram is worth it when the text itself attests at least three items
    of one shape. A one-line definition never qualifies, and an answer that
    already carries a Mermaid fence is left alone (the reader asked for that
    picture already).
    """
    text = str(text or "")
    if len(text) > 50000:
        return None          # an answer this long is not one process to draw
    if "```mermaid" in text or "```diagram" in text:
        return None
    # A record listing is a table, not a process to draw.  Auto-attaching a
    # timeline of the date column(s) produces a graph made of unrelated cell
    # text (meetings, issues, trips).  Only an explicit diagram/explanation
    # request may turn tabular output into a picture.
    if re.search(r"(?m)^\s*\|.+\|\s*$\n\s*\|[\s:|-]+\|\s*$", text):
        asked = bool(re.search(
            r"\b(?:explain|diagram|flowchart|mermaid|chart|visuali[sz]e|"
            r"timeline|sequence|state\s+machine|walk\s+through|describe)\b",
            question or "", re.I))
        if not asked:
            return None
    head = text.lstrip()[:200]
    if head.startswith(("{", "[")) and '"status"' in head:
        # a serialized result envelope is machine output, not an explanation:
        # the JSON happens to contain sentences, but a diagram of them would
        # be a diagram of the wire format
        return None
    st = structure(text, question)
    if not st["kind"]:
        return None
    need = 2 if st["kind"] == "timeline" else 3
    if len(st["items"]) < need:
        return None
    if _EXPLAIN_Q.search(question or ""):
        return st["kind"]
    # Nobody asked for an explanation: only text that is unmistakably a
    # process earns a picture. A numbered shopping list has the same shape
    # as numbered steps, so a bare list is not enough on its own.
    if st["kind"] in ("state", "sequence", "timeline"):
        return st["kind"]
    cues = len(re.findall(r"\b(?:first|then|next|after|finally|step)\b",
                          text, re.I))
    if st["kind"] == "flowchart" and len(st["items"]) >= 4 \
            and len(text) >= 240 and cues >= 2:
        return "flowchart"
    return None


# ---------------------------------------------------------------- builders

def _flow(st):
    items = st["items"][:12]
    lines = ["flowchart TD"]
    for i, it in enumerate(items):
        lbl = label(it["text"])
        if it.get("branch"):
            lines.append('    n%d{"%s"}' % (i + 1, lbl))
        else:
            lines.append('    n%d["%s"]' % (i + 1, lbl))
    for i in range(len(items) - 1):
        nxt = items[i + 1]
        if items[i].get("branch") and _ALT_RE.search(nxt["text"]):
            lines.append("    n%d -->|otherwise| n%d" % (i + 1, i + 2))
        else:
            lines.append("    n%d --> n%d" % (i + 1, i + 2))
    return "\n".join(lines)


def _seq(st):
    parts = st.get("participants") or []
    ids = {p: "p%d" % (i + 1) for i, p in enumerate(parts)}
    lines = ["sequenceDiagram"]
    for p in parts:
        lines.append("    participant %s as %s"
                     % (ids[p], label(p, 32) or ids[p]))
    for m in st["items"][:14]:
        a, b = ids.get(m["from"]), ids.get(m["to"])
        if not a or not b:
            continue
        arrow = "-->>" if m.get("reply") else "->>"
        msg = _text(m["msg"], 60).replace(":", " -") or "message"
        lines.append("    %s%s%s: %s" % (a, arrow, b, msg))
    return "\n".join(lines)


def _state(st):
    names, order = {}, []
    for t in st["items"]:
        for n in (t["from"], t["to"]):
            if n and n not in names:
                names[n] = "s%d" % (len(names) + 1)
                order.append(n)
    lines = ["stateDiagram-v2"]
    for n in order:
        lines.append('    state "%s" as %s' % (label(n, 32), names[n]))
    first = st.get("initial") or (st["items"][0]["from"] if st["items"] else "")
    if first and first in names:
        lines.append("    [*] --> %s" % names[first])
    for t in st["items"][:16]:
        if not t["from"] or not t["to"]:
            continue
        edge = "    %s --> %s" % (names[t["from"]], names[t["to"]])
        if t.get("event"):
            edge += " : %s" % _text(t["event"], 40)
        lines.append(edge)
    return "\n".join(lines)


def _timeline(st):
    lines = ["timeline"]
    if st.get("title"):
        lines.append("    title %s" % _text(st["title"], 60))
    events = 0
    for e in st["items"][:12]:
        when, what = _text(e["when"], 20), _text(e["text"], 70)
        if not when or not what:
            continue
        lines.append("    %s : %s" % (when, what))
        events += 1
    return "\n".join(lines) if events else ""


_BUILDERS = {"flowchart": _flow, "sequence": _seq, "state": _state,
             "timeline": _timeline}


def build(st, title=None):
    """Mermaid source for a structure() result ('' when it has no shape)."""
    kind = (st or {}).get("kind")
    if not kind or not st.get("items"):
        return ""
    st = dict(st)
    if title:
        st["title"] = title
    return _BUILDERS[kind](st)


# --------------------------------------------------------- AST code flowchart

def _unparse(node, limit=44):
    try:
        raw = ast.unparse(node)
    except Exception:
        _fell_back()
        return ""
    raw = " ".join(raw.split())
    return label(raw, limit)


def _call_name(call):
    if not isinstance(call, ast.Call):
        return ""
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return _unparse(f, 24)


def _first_str_arg(call):
    if isinstance(call, ast.Call) and call.args:
        a0 = call.args[0]
        if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
            return a0.value
    return ""


def _human_ident(name):
    """Turn a snake_case or dotted identifier into a clean readable phrase."""
    s = str(name or "").strip()
    if "." in s:
        s = s.split(".")[-1]
    s = s.replace("_", " ").strip()
    return s


def _sentence_case(text, limit=36):
    """Capitalize and trim a flowchart node label so it never clips."""
    s = label(text, limit)
    if not s:
        return ""
    return s[0].upper() + s[1:]


def _human_cond(node):
    """Turn a Python AST condition into a short, human-readable question."""
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left = _human_ident(_unparse(node.left, 20))
        op = node.ops[0]
        right = node.comparators[0]
        if isinstance(right, ast.Constant) and right.value is None:
            if isinstance(op, ast.IsNot):
                return _sentence_case("%s provided?" % left, 32)
            if isinstance(op, ast.Is):
                return _sentence_case("%s missing?" % left, 32)
    return _sentence_case(_unparse(node, 30) + "?", 32)


def _human_expr(node):
    """Turn a Python AST expression/call into a concise action phrase."""
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        arg0 = _first_str_arg(node)
        if cname == "open":
            target = _human_ident(_unparse(node.args[0], 18)) if node.args else "file"
            mode = _first_str_arg(ast.Call(func=node.func, args=node.args[1:], keywords=[]))
            if "w" in mode or "a" in mode:
                return _sentence_case("Open %s for writing" % target, 32)
            return _sentence_case("Open %s" % target, 32)
        if cname == "nullcontext" and node.args:
            return _sentence_case("Use %s" % _human_ident(_unparse(node.args[0], 18)), 32)
        if cname == "write":
            return "Write output"
        if cname == "read":
            return "Read input"
        if cname and cname[0].isupper():
            return _sentence_case("Create %s" % cname, 32)
        verb = _human_ident(cname)
        if arg0:
            return _sentence_case("%s (%s)" % (verb, arg0), 32)
        return _sentence_case(verb, 32)
    return _sentence_case(_unparse(node, 32), 32)


def _stmt_label(stmt):
    if isinstance(stmt, ast.Assign):
        val = stmt.value
        if isinstance(val, ast.Call):
            return _human_expr(val)
        tgt = _human_ident(_unparse(stmt.targets[0], 18)) if stmt.targets else ""
        return _sentence_case("Set %s" % tgt, 32)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return _human_expr(stmt.value)
    if isinstance(stmt, ast.Return):
        if stmt.value is None:
            return "Return"
        return _sentence_case("Return %s" % _human_ident(_unparse(stmt.value, 22)), 32)
    return _sentence_case(_unparse(stmt, 32), 32)


def code_flowchart(code, title=""):
    """Build a validated execution flowchart from an attested Python snippet.

    Turns real control flow (`if`/`else`, ternary `IfExp` including inside
    `with`, `for`/`while` loops, `try`/`except`, and grouped setup calls) into
    a branching Mermaid ``flowchart TD``. Returns ``""`` when the snippet is
    not valid Python or has fewer than 3 execution nodes.
    """
    src = str(code or "").strip("\n")
    if not src:
        return ""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    body = list(tree.body)
    # If the snippet is a single function definition, chart its body!
    if len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        fn = body[0]
        body = list(fn.body)
        if not title:
            title = fn.name

    lines = ["flowchart TD"]
    edges = []
    counter = [0]

    def add_node(text, diamond=False):
        counter[0] += 1
        nid = "n%d" % counter[0]
        lbl = label(text, 48) or nid
        if diamond:
            lines.append('    %s{"%s"}' % (nid, lbl))
        else:
            lines.append('    %s["%s"]' % (nid, lbl))
        return nid

    def connect(prevs, nxt):
        for p, elbl in prevs:
            if elbl:
                edges.append("    %s -->|%s| %s" % (p, label(elbl, 20), nxt))
            else:
                edges.append("    %s --> %s" % (p, nxt))

    def emit_stmts(stmts, incoming):
        cur = list(incoming)
        i = 0
        while i < len(stmts):
            st = stmts[i]
            # Skip bare docstrings / imports
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                i += 1
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) \
                    and isinstance(st.value.value, str):
                i += 1
                continue
            # Group consecutive calls to the same method (e.g. add_argument)
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                cname = _call_name(st.value)
                group = [st.value]
                j = i + 1
                while j < len(stmts) and isinstance(stmts[j], ast.Expr) \
                        and isinstance(stmts[j].value, ast.Call) \
                        and _call_name(stmts[j].value) == cname:
                    group.append(stmts[j].value)
                    j += 1
                if len(group) >= 2:
                    arg_names = [a for a in (_first_str_arg(c) for c in group) if a]
                    verb = _human_ident(cname)
                    if arg_names:
                        txt = _sentence_case("%s: %s" % (verb, ", ".join(arg_names[:3])), 32)
                    else:
                        txt = _sentence_case("%s (%dx)" % (verb, len(group)), 32)
                    nid = add_node(txt)
                    connect(cur, nid)
                    cur = [(nid, "")]
                    i = j
                    continue
            # `if` statement -> decision diamond with Yes/No branches
            if isinstance(st, ast.If):
                cond = _human_cond(st.test)
                did = add_node(cond, diamond=True)
                connect(cur, did)
                yes_exits = emit_stmts(st.body, [(did, "Yes")])
                if st.orelse:
                    no_exits = emit_stmts(st.orelse, [(did, "No")])
                else:
                    no_exits = [(did, "No")]
                cur = yes_exits + no_exits
                i += 1
                continue
            # `with` statement — if context_expr is a ternary IfExp, draw the branch!
            if isinstance(st, ast.With):
                for item in st.items:
                    ce = item.context_expr
                    if isinstance(ce, ast.IfExp):
                        cond = _human_cond(ce.test)
                        did = add_node(cond, diamond=True)
                        connect(cur, did)
                        yes_id = add_node(_human_expr(ce.body))
                        no_id = add_node(_human_expr(ce.orelse))
                        connect([(did, "Yes")], yes_id)
                        connect([(did, "No")], no_id)
                        cur = [(yes_id, ""), (no_id, "")]
                    else:
                        wid = add_node(_human_expr(ce))
                        connect(cur, wid)
                        cur = [(wid, "")]
                cur = emit_stmts(st.body, cur)
                i += 1
                continue
            # `for` / `while` loop -> loop diamond with Repeat/Done
            if isinstance(st, (ast.For, ast.While)):
                cond = ("for %s in %s" % (_unparse(st.target, 14), _unparse(st.iter, 22))
                        if isinstance(st, ast.For)
                        else "while %s?" % _unparse(st.test, 34))
                lid = add_node(cond, diamond=True)
                connect(cur, lid)
                body_exits = emit_stmts(st.body, [(lid, "Next")])
                for be, blbl in body_exits:
                    edges.append("    %s --> %s" % (be, lid))
                cur = [(lid, "Done")]
                i += 1
                continue
            # `try` / `except` -> normal flow + Error branch
            if isinstance(st, ast.Try):
                try_exits = emit_stmts(st.body, cur)
                err_exits = []
                for h in st.handlers[:2]:
                    hname = _unparse(h.type, 24) if h.type else "Exception"
                    hid = add_node("except %s" % hname)
                    if try_exits:
                        edges.append("    %s -->|Error| %s" % (try_exits[0][0], hid))
                    err_exits.extend(emit_stmts(h.body, [(hid, "")]))
                cur = try_exits + err_exits
                i += 1
                continue
            # Ordinary statement
            lbl = _stmt_label(st)
            if lbl:
                nid = add_node(lbl)
                connect(cur, nid)
                cur = [(nid, "")]
            i += 1
        return cur

    emit_stmts(body, [])
    if counter[0] < 3 or not edges:
        return ""
    out = "\n".join(lines + edges)
    return out if validate(out)["ok"] else ""


# ---------------------------------------------------------------- assist

def _fallback_flow(text, title):
    """A last-resort three-node summary, only from sentences that exist."""
    sents = _sentences(text)[:4]
    if len(sents) < 3:
        return ""
    st = {"kind": "flowchart", "title": title,
          "items": [{"text": s, "branch": False} for s in sents]}
    return _flow(st)


def assist(text, question="", mode="deterministic", generator=None,
           max_repairs=2):
    """Decide, build and validate a diagram for one explanation.

    Returns a dict: ``attached``, ``kind``, ``mermaid``, ``valid``,
    ``repairs``, ``failed``, ``fallback``, ``mode``, ``latency_ms`` and
    ``why``. ``attached`` is False for a simple answer; that is a
    decision, not an error.
    """
    t0 = time.perf_counter()
    out = {"attached": False, "kind": None, "mermaid": "", "valid": None,
           "repairs": 0, "failed": False, "fallback": False,
           "mode": mode, "latency_ms": 0.0, "why": ""}
    text = str(text or "")
    kind = useful(text, question)
    if not kind:
        out["why"] = "not multi-step"
        out["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return out
    st = structure(text, question)
    out["kind"] = kind
    det = build(st)
    if not det:
        out["why"] = "no structure to draw"
        out["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return out
    cand, errors = det, []
    if mode == "model-assisted" and callable(generator):
        cand = ""
        for attempt in range(max_repairs + 1):
            try:
                cand = str(generator(text, errors) or "")
            except Exception as e:                # a generator is untrusted
                _fell_back()
                errors = [{"line": 0, "message": "generator error: %s" % e}]
                cand = ""
            check = validate(cand)
            if check["ok"]:
                break
            errors = check["errors"]
            out["repairs"] = attempt + 1
        else:
            out["failed"] = True
            out["fallback"] = True
            cand = det
    check = validate(cand)
    if not check["ok"]:
        # a template that does not validate is a bug, not a diagram: refuse
        # rather than ship a broken fence
        out["failed"] = True
        alt = _fallback_flow(text, st.get("title"))
        if alt and validate(alt)["ok"]:
            cand, check = alt, validate(alt)
            out["fallback"] = True
        else:
            out["why"] = "candidate failed validation"
            out["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            return out
    out.update({"attached": True, "mermaid": cand, "valid": check["ok"],
                "why": "attached"})
    out["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    return out


def attach(text, result):
    """Append a validated diagram to an answer; idempotent and fence-safe."""
    if not isinstance(result, dict) or not result.get("attached") \
            or not result.get("mermaid"):
        return text
    if "```mermaid" in str(text) or "```diagram" in str(text):
        return text
    return "%s\n\n```mermaid\n%s\n```" % (str(text).rstrip(),
                                          result["mermaid"])


def mermaid_blocks(text):
    """Every fenced Mermaid body in a text, in order (for evaluation)."""
    return [m.group(1).strip() for m in re.finditer(
        r"```mermaid[^\n]*\n(.*?)\n?```", str(text or ""), re.S)]
