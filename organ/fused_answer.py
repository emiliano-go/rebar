"""The fused-answer policy: verified fields decide what a docs answer may say.

The deep-fusion path (``organ/fused_decode.py``) crosses typed fields into the
decoder. A document turn is answered before a decoder is involved at all: the
consumer reads the archive and hands back a value, and that value is what the
person sees. This module is the missing crossing for that lane - the same
:class:`organ.fused_context.FusedContext` fields, built from the archive's
typed ledger and from the exact spans the answer cites, checked with
``fused_context.verify_field``, and used to *verify* or *render* the answer
instead of trusting it.

It is a policy, not an answer source:

* it never looks an answer up. The only inputs are the question, the answer
  the consumer produced, the cited span text and the archive context the
  server already holds;
* it never trains on a benchmark. The checks are type, unit, zero-support and
  date/grounding rules over the fields the archive itself carries;
* it can refuse an answer (an abstention) or render the grounded value more
  canonically, never invent a different value from a hidden source.

Why these checks. A count/duration question answered with prose ("North and
South" for "how long") is not an answer, and a duration of zero is what a
failed subtraction looks like: in the 500-case oracle run every zero answer
was wrong (0/12). A question that asks hours answered in days is a unit
disagreement, not a conversion the system performed. Each of those was
measured to lose nothing that was correct, while the type check alone caught
three unanswerable questions the reader answered.

The mode switch is ``REBAR_FUSION_ANSWER``:

    unset/empty      off (the product default until a full run verifies a win)
    verify           apply the type/unit/zero checks
    render           render the grounded value canonically
    trace            record the field/verification verdict on the result
    all/1/on         every mode
    -name            remove one mode from the set

Env knobs (read at call time):

    REBAR_FUSION_ANSWER       modes, above
    REBAR_FUSION_BUDGET       fused-field character budget (shared)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace

ENV = "REBAR_FUSION_ANSWER"
MODES = ("verify", "shape", "render", "trace")
DEFAULT_MODES = ()

#: How many ledger rows may become fields. The fused prefix is bounded too;
#: this keeps the policy's own work independent of archive size.
MAX_LEDGER_FIELDS = 8
MAX_EVIDENCE_FIELDS = 4
MAX_VALUE = 48
MAX_NAME = 24

#: A number as a reader writes it: digits or the small English words the
#: archive itself uses ("five issues"). The list is deliberately the same one
#: the ledger's extractor understands, not a general number parser.
_NUMBER_WORD = (r"(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|"
                r"eight|nine|ten|eleven|twelve|a couple|a few|several|dozen)")
_NUM_RE = re.compile(r"(?<![\w.])%s(?![\w.])" % _NUMBER_WORD, re.I)
_ZERO_RE = re.compile(r"^\s*(?:0(?:\.0+)?|zero)\b", re.I)
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2})\b",
    re.I)
_MONEY_RE = re.compile(r"[$€£¥]\s?\d|\d+\s*(?:dollars?|euros?|bucks)", re.I)
_TIME_UNIT_RE = re.compile(r"\b(?:second|minute|hour|day|week|month|year)s?\b",
                           re.I)
_UNITS = {
    "second": "time", "seconds": "time", "minute": "time",
    "minutes": "time", "hour": "time", "hours": "time", "day": "time",
    "days": "time", "week": "time", "weeks": "time", "month": "time",
    "months": "time", "year": "time", "years": "time",
    "dollar": "money", "dollars": "money", "euro": "money",
    "euros": "money", "mile": "distance", "miles": "distance",
    "km": "distance", "page": "count", "pages": "count",
}
_UNIT_RE = re.compile(r"\b(%s)\b" % "|".join(sorted(_UNITS, key=len,
                                                   reverse=True)), re.I)
_UNIT_TAIL = (r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
              r"dollars?|euros?|miles?|km|pages?|times?)")
_HEADER_RE = re.compile(
    r"^#+\s*\d*\s*(?:User|Assistant|Human|System)\s*\([^)]*\)\s*", re.I)
_BOLD_HEAD_RE = re.compile(r"^\*\*(.+?)\*\*:?\s*")
_LEAD_ARTICLE_RE = re.compile(
    r"^(?:her|his|my|your|our|their)\s+(?:a|an|the)?\s*", re.I)
_TRAIL_RE = re.compile(
    r"\s+(?:ago|soon|now|today|yesterday|on \w+day|at the .*)$", re.I)
_TYPE_OF_RE = re.compile(
    r"\b(?:type|kind|brand|model|make) of (?:the )?"
    r"([a-z][a-z0-9 ]{2,30}?)(?:\s+(?:is|do|did|have|am|was|are)\b|\?|$)",
    re.I)
# Trailing function words carry no value: an extractive answer that ends
# "at a" was cut mid-phrase.  Only words that cannot end a complete answer
# are listed, so "at home" or "on Monday" stays intact.
_DANGLE = re.compile(
    r"(?:\s+(?:at|a|an|the|of|in|on|for|to|with|and|or|by|from|is|was|"
    r"were|are|be|as|that|which|who|my|your|our|their|its|about|into|over|"
    r"under|than|then|so|but|if|when|where|while))+\s*$", re.I)

_STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how i if in into is it its just me my of on or our so that the their them then
there these they this to was we were what when where which who why will with
would you your
""".split())


# ------------------------------------------------------------------ modes
def modes():
    """The fused-answer modes this process enables (parsed per call)."""
    raw = os.environ.get(ENV) or ""
    if not raw.strip():
        return frozenset(DEFAULT_MODES)
    low = raw.strip().lower()
    if low in ("0", "off", "none", "false"):
        return frozenset()
    out = set()
    for part in raw.replace(";", ",").split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in ("1", "on", "all", "true", "yes"):
            out.update(MODES)
        elif p == "default":
            out.update(DEFAULT_MODES)
        elif p in MODES:
            out.add(p)
        elif p.startswith("-") and p[1:] in MODES:
            out.discard(p[1:])
    return frozenset(out)


def on(mode):
    return mode in modes()


def enabled():
    return bool(modes())


# ------------------------------------------------------------- field build
def _query_stems(query):
    from .consumer.claims import stems
    return stems(query)


def _excerpt(text, query, cap=MAX_VALUE):
    """A query-centred window of ``text``, never longer than ``cap``."""
    text = " ".join(str(text or "").split())
    if len(text) <= cap:
        return text
    low, best = text.lower(), -1
    for tok in sorted({t for t in re.findall(r"[a-z0-9]+", str(query).lower())
                       if len(t) > 2}, key=len, reverse=True):
        at = low.find(tok)
        if at >= 0 and (best < 0 or at < best):
            best = at
    start = max(0, best - cap // 3) if best >= 0 else 0
    return text[start:start + cap]


def _ledger(docs):
    ctx = (docs or {}).get("ctx") if isinstance(docs, dict) else None
    raw = ctx.get("ledger") if isinstance(ctx, dict) else None
    if not raw:
        return None
    try:
        from .consumer.ledger import LedgerIndex
        return LedgerIndex.from_dict(raw)
    except Exception:
        return None


def fields_for(query, docs=None, span_text="", budget_chars=None):
    """The bounded, verified field context this answer turn may fuse.

    Three sources, all already in the server's hand: the archive's typed
    ledger rows that share words with the question, the ledger's matching
    claim sentences, and the exact cited span. A field keeps its source id,
    so the trace can say which row supported (or missed) the answer.
    """
    from . import fused_context as FC
    fields = []
    terms = _query_stems(query)
    led = _ledger(docs)
    if led is not None and terms:
        try:
            entries = led.lookup(terms=set(terms))
        except Exception:
            entries = []
        superseded = {e.get("supersedes") for e in led.entries
                      if e.get("supersedes")}
        for e in entries:
            if len(fields) >= MAX_LEDGER_FIELDS:
                break
            value = str(e.get("value") or "")
            if not value:
                # an event's number often lives in its subject ("30 videos
                # so far"); it is still the archive's own statement
                subject = str(e.get("subject") or "")
                if _NUM_RE.search(subject):
                    value = subject
            if not value:
                continue
            shared = len(set(terms) & _query_stems(
                " ".join(str(e.get(k) or "") for k in
                         ("subject", "predicate", "value", "unit"))))
            fields.append(FC.FusedField(
                name=(str(e.get("predicate") or e.get("kind") or "row")
                      [:MAX_NAME] or "row"),
                value=value[:MAX_VALUE],
                kind=("state" if e.get("kind") == "state" else "record"),
                source_id="ledger:%s" % (e.get("event_id") or len(fields)),
                score=float(shared) / max(1, len(terms)),
                verified=bool(e.get("date") or e.get("valid_from")),
                stale=(e.get("event_id") in superseded),
                evidence=str(e.get("subject") or "")))
        try:
            claims = led.evidence(query, limit=MAX_EVIDENCE_FIELDS)
        except Exception:
            claims = []
        for row in claims:
            sentence = str(row.get("text") or "")
            if not sentence:
                continue
            fields.append(FC.FusedField(
                name="claim", value=_excerpt(sentence, query),
                kind="evidence",
                source_id="claim:%s" % (row.get("session_id") or len(fields)),
                score=float(row.get("score") or 0.0),
                evidence=sentence))
    if span_text:
        fields.append(FC.FusedField(
            name="span", value=_excerpt(span_text, query), kind="evidence",
            source_id="span:cited", score=1.0, evidence=str(span_text)))
    budget = (FC.budget() if budget_chars is None else int(budget_chars))
    ctx = FC.FusedContext(query=str(query or ""), fields=tuple(fields[:12]),
                          budget=budget, adapter="answer")
    verification = {}
    for f in ctx.fields:
        try:
            verification[f.source_id] = FC.verify_field(f, query)
        except Exception:
            verification[f.source_id] = {"field": f.name, "source": f.source_id,
                                         "value": f.value, "ok": False,
                                         "reasons": ["verification failed"]}
    return replace(ctx, verification=verification)


# ------------------------------------------------------------- answer shape
def expected_type(query):
    """What shape the question asks for: count, duration, money, date, other.

    The vocabulary is the question's own ("how many", "how long", "how much",
    "when"), never a benchmark or a scorer.
    """
    q = str(query or "").lower()
    if re.search(r"\bhow (?:many|much|long|often)\b", q) \
            or re.search(r"\bnumber of\b", q):
        if re.search(r"\bhow long\b", q) or re.search(
                r"\bhow many (?:days?|weeks?|months?|years?|hours?|minutes?)\b",
                q):
            return "duration"
        if re.search(r"\bhow much\b", q) and re.search(
                r"\b(?:cost|pay|spend|save|price|money|dollars?|earn)\b", q):
            return "money"
        if re.search(r"\bhow often\b", q):
            return "freq"
        return "count"
    if re.match(r"^\s*(?:when|what date|which date|what year|which year)\b", q):
        return "date"
    return "other"


def answer_type(answer):
    """What shape the answer actually has, by the same small vocabulary."""
    text = str(answer or "")
    if _MONEY_RE.search(text):
        return "money"
    if _DATE_RE.search(text) and not _TIME_UNIT_RE.search(text):
        return "date"
    if _NUM_RE.search(text):
        return "count"
    return "text"


def type_mismatch(query, answer):
    want, got = expected_type(query), answer_type(answer)
    if want in ("count", "duration", "freq") and got != "count":
        return True
    if want == "money" and got not in ("money", "count"):
        return True
    if want == "date" and got not in ("date", "count"):
        return True
    return False


def _units(text):
    return [m.group(1).lower() for m in _UNIT_RE.finditer(str(text or ""))]


def unit_mismatch(query, answer):
    """Asked unit vs answer unit: same dimension, different unit.

    Only a real disagreement rejects. "how many hours" answered "0.62 days"
    is a unit the system did not convert; "how many hours" answered "15" is a
    bare number, which is accepted.
    """
    asked, got = _units(query), _units(answer)
    if not asked or not got:
        return ()
    for a in asked:
        for b in got:
            if _UNITS[a] == _UNITS[b] and a.rstrip("s") != b.rstrip("s"):
                return (a, b)
    return ()


def zero_unsupported(answer, ctx):
    """A zero answer is kept only when a fused field itself carries zero.

    A failed subtraction renders as "0 days"; a real zero is something the
    archive said. Without a field saying it, the zero is the failure shape.
    """
    if not _ZERO_RE.search(str(answer or "")):
        return False
    for f in (ctx.fields if ctx else ()):
        if _ZERO_RE.search(str(f.value or "")):
            return False
    return True


def _trim_dangling(text):
    """Drop trailing function words that cannot end an answer."""
    out = " ".join(str(text or "").split())
    while out:
        new = _DANGLE.sub("", out).strip(" ,;:-")
        if new == out:
            break
        if not new:
            return out
        out = new
    return out


def _complete_token(text, span_text):
    """Reattach a token the answer cut in half, using the cited span.

    Extractive answers sometimes stop inside a hyphenated or numeric token
    ("Ford F" from "Ford F-150").  The span the answer cites is evidence,
    not a source of new content, so completion only ever extends the last
    token with the span's own continuation and only when the preceding word
    also matches.
    """
    words = str(text or "").split()
    span = str(span_text or "")
    if len(words) < 2 or not span:
        # A one-token answer is a complete value ("10", "2"); there is no
        # preceding word to prove the token is the same occurrence, and a
        # span full of "10-20" must not turn "10" into "10-20".
        return text
    last = words[-1]
    if not re.fullmatch(r"[A-Za-z0-9]{1,6}", last) or last.isdigit():
        return text
    prev = words[-2]
    if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(last), span):
        # The span also has the token standing alone: the answer's token is
        # complete, and a longer neighbour is a different value.
        return text
    m = re.search(r"(?<![\w-])%s\s+(%s[\w./+#-]*)"
                  % (re.escape(prev), re.escape(last)), span)
    if not m:
        return text
    full = m.group(1)
    if full == last or not re.search(r"[-+./#\d]", full[len(last):]):
        return text
    return " ".join(words[:-1] + [full])


def shape(query, answer, span_text=""):
    """Safe surface shaping: trim a dangling tail, reattach a split token.

    It never adds content of its own: the tail it drops is function words
    and the token it completes comes from the cited span.
    """
    return _complete_token(_trim_dangling(answer), span_text)


def render(query, answer):
    """The grounded value, canonically: no header, article, unit echo or tail.

    Only shapes the question already names are changed - a unit the question
    asked for is dropped from the value ("2 months" -> "2" when it asked how
    many months), and an asked head noun completes a modifier answer ("what
    type of rice" + "Japanese short-grain" -> "... rice").
    """
    p = _HEADER_RE.sub("", str(answer or ""))
    p = _BOLD_HEAD_RE.sub("", p)
    p = _LEAD_ARTICLE_RE.sub("", p).strip()
    if re.match(r"^\s*how (?:many|much|long|often)\b", str(query or ""), re.I):
        m = re.match(r"\s*(-?\d+(?:[.,]\d+)?)\s*(%s)?\b(.*)$"
                     % _UNIT_TAIL, p, re.I)
        if m:
            unit = m.group(2) or ""
            if unit and unit.lower().rstrip("s") in str(query).lower():
                p = m.group(1)
            p = _TRAIL_RE.sub("", p).strip()
    m = _TYPE_OF_RE.search(str(query or ""))
    if m:
        noun = re.sub(r"^(?:my|your|our|the)\s+", "", m.group(1).strip().lower())
        if noun and noun not in p.lower():
            p = (p.rstrip() + " " + noun).strip()
    return p


# ------------------------------------------------------------------ policy
@dataclass(frozen=True)
class Decision:
    """What the policy did with one answer: kept, rendered or refused."""

    status: str
    value: str
    reason: str = ""
    trace: dict = field(default_factory=dict)


def decide(query, status, value, docs=None, span_text="", user=None):
    """Verify (and optionally render) a docs answer against fused fields.

    A no-op unless a mode is on: the caller's status and value come back
    unchanged, so the product path is byte-identical by default.
    """
    if not enabled() or status != "answer" or not value:
        return Decision(status, value)
    ctx = fields_for(query, docs=docs, span_text=span_text)
    want, got = expected_type(query), answer_type(value)
    reason = ""
    if on("verify"):
        if type_mismatch(query, value):
            reason = ("the answer is not a %s: %r" % (want, str(value)[:80]))
        elif unit_mismatch(query, value):
            a, b = unit_mismatch(query, value)
            reason = "the answer is in %s, the question asks %s" % (b, a)
        elif zero_unsupported(value, ctx):
            reason = "zero is not a value the archive states"
    rendered = value
    if on("shape"):
        rendered = shape(query, rendered, span_text)
    if on("render") and not reason:
        rendered = render(query, rendered)
    trace = {}
    if on("trace") or reason or rendered != value:
        matched = [f.source_id for f in ctx.fields
                   if f.value and str(f.value).lower() in str(value).lower()]
        missed = [f.source_id for f in ctx.fields
                  if f.source_id not in matched]
        trace = {
            "modes": sorted(modes()),
            "fields": len(ctx.fields),
            "verified": sum(1 for v in ctx.verification.values()
                            if v.get("ok")),
            "matched": matched,
            "missed": missed,
            "fingerprint": ctx.fingerprint(),
            "expected": want,
            "answer_type": got,
            "units": {"asked": _units(query), "answer": _units(value)},
            "verdict": "abstain" if reason else (
                "render" if rendered != value else "answer"),
            "reason": reason,
            "before": str(value)[:160],
            "after": str(rendered)[:160],
        }
        if on("trace"):
            try:
                from . import fused_decode
                fused_decode.note_proposal(
                    rendered, ctx, adapter="answer", rows=0,
                    reason=reason or "verified")
            except Exception:
                pass
    if reason:
        return Decision("abstain", reason, reason, trace)
    return Decision("answer", rendered, "", trace)
