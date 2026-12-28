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

The mandatory policy is always on: ``verify``, ``render`` and ``trace`` run on
every docs answer. ``REBAR_FUSION_ANSWER`` only selects *extra* modes:

    unset/empty      the mandatory core (verify,render,trace)
    0/off/none       the same core: off is a no-op, not a disable
    all/1/on         every mode
    -name            remove an optional mode; verify/render/trace stay

The core modes: ``verify`` applies the type/unit/zero checks, ``render``
renders the value safely, and ``trace`` records the field/verification
verdict on the result. The optional ``compose`` mode adds the typed answer
plan of ``organ/answer_plan.py``: it recomputes a two-event interval from
dated ledger entries when both events match confidently, strips the archive
wrapper and refuses a value that is only the question again. It is measured
as a small, non-regressive gain (EM unchanged, F1 and judge up), and is not
part of the mandatory core.

Env knobs (read at call time):

    REBAR_FUSION_ANSWER       modes, above
    REBAR_FUSION_BUDGET       fused-field character budget (shared)
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re
from dataclasses import dataclass, field, replace

ENV = "REBAR_FUSION_ANSWER"
MODES = ("verify", "render", "trace", "compose")
DEFAULT_MODES = ("verify", "render", "trace")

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
                r"eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
                r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
                r"fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
                r"a couple|a few|several|dozen)")
_NUM_RE = re.compile(r"(?<![\w.])%s(?![\w.])" % _NUMBER_WORD, re.I)
_ZERO_RE = re.compile(r"^\s*(?:0(?:\.0+)?|zero)\b", re.I)
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2})\b",
    re.I)
_MONEY_RE = re.compile(r"[$€£¥]\s?\d|\d+\s*(?:dollars?|euros?|bucks)", re.I)
_TIME_UNIT_RE = re.compile(r"\b(?:second|minute|hour|day|week|month|year)s?\b",
                           re.I)
#: unit word -> (dimension, canonical singular). Aliases matter: "mins" and
#: "minutes" are the same unit, while "hours" and "days" are not - without a
#: canonical name the alias pair reads as a disagreement.
_UNITS = {
    "second": ("time", "second"), "seconds": ("time", "second"),
    "sec": ("time", "second"), "secs": ("time", "second"),
    "minute": ("time", "minute"), "minutes": ("time", "minute"),
    "min": ("time", "minute"), "mins": ("time", "minute"),
    "hour": ("time", "hour"), "hours": ("time", "hour"),
    "hr": ("time", "hour"), "hrs": ("time", "hour"),
    "day": ("time", "day"), "days": ("time", "day"),
    "week": ("time", "week"), "weeks": ("time", "week"),
    "month": ("time", "month"), "months": ("time", "month"),
    "year": ("time", "year"), "years": ("time", "year"),
    "dollar": ("money", "dollar"), "dollars": ("money", "dollar"),
    "euro": ("money", "euro"), "euros": ("money", "euro"),
    "mile": ("distance", "mile"), "miles": ("distance", "mile"),
    "km": ("distance", "km"),
    "page": ("count", "page"), "pages": ("count", "page"),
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
_TYPE_OF_RE = re.compile(
    r"\b(?:type|kind) of (?:the )?"
    r"([a-z][a-z0-9 ]{2,30}?)(?:\s+(?:is|do|did|have|am|was|are)\b|\?|$)",
    re.I)

_STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how i if in into is it its just me my of on or our so that the their them then
there these they this to was we were what when where which who why will with
would you your
""".split())


# ------------------------------------------------------------------ modes
def modes():
    """The fused-answer modes this process enables (parsed per call).

    ``DEFAULT_MODES`` is mandatory and always included; the env var can only
    add optional modes. An off value or a ``-name`` that names a core mode is
    a no-op, so no setting can take the policy out of the answer path.
    """
    raw = os.environ.get(ENV) or ""
    if not raw.strip():
        return frozenset(DEFAULT_MODES)
    low = raw.strip().lower()
    if low in ("0", "off", "none", "false"):
        return frozenset(DEFAULT_MODES)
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
    return frozenset(out | set(DEFAULT_MODES))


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
        # from_dict keeps the entry dicts by reference and reindex() writes
        # ``supersedes`` back into them: a read-only policy must not mutate
        # the archive context it was handed, so it gets its own rows.
        if isinstance(raw, dict):
            raw = dict(raw, entries=[dict(e) for e in raw.get("entries") or []])
        return LedgerIndex.from_dict(raw)
    except Exception:
        _fell_back()
        return None


def _secret(*texts):
    """The fused-context secret rule, applied to this lane's own fields."""
    from . import fused_context as _fc
    # The public name: a rename of the private one would turn this check into
    # a silent False, and a credential would ride into a trace or a prompt.
    return bool(_fc.is_secret(*texts))


def fields_for(query, docs=None, span_text="", budget_chars=None, user=None):
    """The bounded, verified field context this answer turn may fuse.

    Three sources, all already in the server's hand: the archive's typed
    ledger rows that share words with the question, the ledger's matching
    claim sentences, and the exact cited span. A field keeps its source id,
    so the trace can say which row supported (or missed) the answer.

    Owner isolation is re-checked here, not assumed: a ledger row that names
    an owner other than ``user`` is dropped before it can reach a check or a
    trace, the same rule ``fused_context.from_items`` applies to envelopes.
    """
    from . import fused_context as FC
    fields = []
    terms = _query_stems(query)
    led = _ledger(docs)
    if led is not None and terms:
        try:
            entries = led.lookup(terms=set(terms))
        except Exception:
            _fell_back()
            entries = []
        superseded = {e.get("supersedes") for e in led.entries
                      if e.get("supersedes")}
        for e in entries:
            if len(fields) >= MAX_LEDGER_FIELDS:
                break
            owner = e.get("owner")
            if not FC.owner_visible(owner, user):
                continue
            value = str(e.get("value") or "")
            if not value:
                # an event's number often lives in its subject ("30 videos
                # so far"); it is still the archive's own statement
                subject = str(e.get("subject") or "")
                if _NUM_RE.search(subject):
                    value = subject
            if not value:
                continue
            if _secret(e.get("subject"), e.get("predicate"), value,
                       e.get("evidence_span")):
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
                owner=owner,
                evidence=str(e.get("subject") or "")))
        try:
            claims = led.evidence(query, limit=MAX_EVIDENCE_FIELDS)
        except Exception:
            _fell_back()
            claims = []
        for row in claims:
            sentence = str(row.get("text") or "")
            if not sentence:
                continue
            owner = row.get("owner")
            if not FC.owner_visible(owner, user):
                continue
            if _secret(sentence):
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
    ctx = FC.FusedContext(query=str(query or ""),
                          fields=tuple(fields[:FC.MAX_FIELDS]),
                          budget=budget)
    verification = {}
    for f in ctx.fields:
        try:
            verification[f.source_id] = FC.verify_field(f, query)
        except Exception:
            _fell_back()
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


_PREFERENCE_RE = re.compile(
    r"\b(?:prefer|preference|favorite|favourite|recommend|suggest|"
    r"would i (?:like|enjoy)|do i like|i like|i love|i enjoy)\b", re.I)


def preference_intent(query):
    """Whether the question asks for a taste, not a fact with a shape.

    A preference answer is prose by nature and its gold is a rubric, not a
    value: refusing it for "not being a count" would throw away the only
    answer the question can have. The shape checks skip these turns; the
    evidence fields are still built, so a trace mode can report them.
    """
    return bool(_PREFERENCE_RE.search(str(query or "")))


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
        # "how much" asks for an amount, and an amount can be money: a
        # currency answer is the shape that question can have, so refusing
        # it would throw away a correct "$120" for asking for a count.
        if got == "money" and re.search(r"\bhow much\b",
                                           str(query or ""), re.I):
            return False
        return True
    if want == "money" and got not in ("money", "count"):
        return True
    if want == "date" and got not in ("date", "count"):
        return True
    return False


def _units(text):
    return [_UNITS[m.group(1).lower()][1]
            for m in _UNIT_RE.finditer(str(text or ""))]

_ASKED_UNIT_RE = re.compile(
    r"\bhow (?:many|much)\s+(%s)\b" % _UNIT_TAIL, re.I)


def _asked_units(query):
    """The unit the question asks the ANSWER in, when it names one.

    Only "how many hours", "how many days" etc. name the answer's unit.
    A unit word elsewhere in the question is part of the question's own
    setting, not a demand on the answer: "How much time do I practice
    every day?" asks for a duration, and its "day" is the frequency, not
    the unit - reading it as the asked unit converted "30 minutes" into
    "0 days" and refused a correct answer.
    """
    m = _ASKED_UNIT_RE.search(str(query or ""))
    if not m:
        return []
    key = m.group(1).lower()
    return [_UNITS[key][1]] if key in _UNITS else []


def unit_mismatch(query, answer):
    """Asked unit vs answer unit: same dimension, different unit.

    Only a real disagreement rejects. "how many hours" answered "0.62 days"
    is a unit the system did not convert; "how many hours" answered "15" is a
    bare number, which is accepted.
    """
    asked, got = _asked_units(query), _units(answer)
    if not asked or not got:
        return ()
    # The asked unit appearing anywhere in a compound answer ("2 hours 30
    # minutes" for "how many hours") is a conversion the answer already did.
    if any(a in got for a in asked):
        return ()
    a, b = asked[0], got[0]
    if _UNITS[a][0] == _UNITS[b][0] and a != b:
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


def render(query, answer, evidence=""):
    """The grounded value, safely: no header, article or missing head noun.

    An asked head noun completes a modifier answer ("what type of rice" +
    "Japanese short-grain" -> "... rice") only when the completed phrase is
    grounded in the evidence the answer cites; without an evidence text the
    completion is the caller's explicit request (a unit test).
    """
    if "```" in str(answer or ""):
        return str(answer)
    p = _HEADER_RE.sub("", str(answer or ""))
    p = _BOLD_HEAD_RE.sub("", p)
    p = _LEAD_ARTICLE_RE.sub("", p).strip()
    if not p and str(answer or "").strip():
        # A value that was only a bold label ("**Software glitches**") is
        # stripped to nothing by the furniture rules.  Empty is not a safer
        # rendering of a non-empty answer: keep the words, drop the markers.
        p = re.sub(r"[*_#`]+", "", str(answer)).strip()
    m = _TYPE_OF_RE.search(str(query or ""))
    if m:
        noun = re.sub(r"^(?:my|your|our|the)\s+", "", m.group(1).strip().lower())
        # An answer that already ends in the noun's head word is complete:
        # "70-200mm zoom lens" plus "camera lens" would name the lens twice.
        head = noun.split()[-1] if noun else ""
        ended = bool(head) and bool(re.search(
            r"(?<![\w-])%s$" % re.escape(head), p.lower()))
        if noun and noun not in p.lower() and not ended:
            cand = (p.rstrip() + " " + noun).strip()
            if not evidence or cand.lower() in str(evidence).lower():
                p = cand
    return p


#: Exact time factors only: a month or a year is a calendar length, not a
#: conversion, so those never convert.
_TIME_SECONDS = {"second": 1.0, "minute": 60.0, "hour": 3600.0,
                 "day": 86400.0, "week": 604800.0}


def convert_units(query, answer):
    """The answer converted to the unit the question asked, or "".

    Only a same-dimension, exactly convertible pair converts (time units with
    a fixed factor). The converted value keeps the asked unit so the answer
    still reads as what was asked; a value within 5% of a whole number is
    rounded, because a count of hours is not reported as 14.88.
    """
    asked, got = _asked_units(query), _units(answer)
    if not asked or not got:
        return ""
    a, b = asked[0], got[0]
    if a == b or a not in _TIME_SECONDS or b not in _TIME_SECONDS:
        return ""
    m = re.search(r"(-?\d+(?:[.,]\d+)?)\s*%ss?\b" % b, answer, re.I)
    if not m:
        return ""
    value = float(m.group(1).replace(",", ".")) * \
        _TIME_SECONDS[b] / _TIME_SECONDS[a]
    if abs(value - round(value)) <= max(0.05, abs(value) * 0.05):
        text = "%d" % round(value)
    else:
        text = ("%.2f" % value).rstrip("0").rstrip(".")
    return "%s %s%s" % (text, a, "" if text in ("1", "-1") else "s")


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

    The mandatory modes (verify, render, trace) always run; only an answer
    that is not an answer (another status or no value) comes back unchanged.
    """
    if not enabled() or status != "answer" or not value:
        return Decision(status, value)
    ctx = fields_for(query, docs=docs, span_text=span_text, user=user)
    want, got = expected_type(query), answer_type(value)
    reason = ""
    converted = ""
    if on("verify") and not preference_intent(query):
        if type_mismatch(query, value):
            reason = ("the answer is not a %s: %r" % (want, str(value)[:80]))
        else:
            mismatch = unit_mismatch(query, value)
            if mismatch:
                # An exactly convertible unit is not a disagreement: the
                # answer is in days and the question asked hours, so do the
                # conversion the question asked for instead of refusing a
                # value the system can compute.
                converted = convert_units(query, value)
                if not converted:
                    a, b = mismatch
                    reason = ("the answer is in %s, the question asks %s"
                              % (b, a))
        if not reason and zero_unsupported(converted or value, ctx):
            reason = "zero is not a value the archive states"
    rendered = converted or value
    if on("render") and not reason and not preference_intent(query):
        rendered = render(query, rendered, span_text)
    # The answer-shape half of the type contract: a value whose surface kind
    # cannot answer the asked kind (a price for a "where", an entity for a
    # "how many", a request echo for a boolean) is refused here, after the
    # docs reader's fallbacks have had their say.  The mandatory verify mode
    # always runs, so this is not an optional policy.
    if on("verify") and not reason and not preference_intent(query):
        try:
            try:
                from .consumer import answer_select as _as
            except ImportError:
                from organ.consumer import answer_select as _as
            if not _as.shape_ok(query, rendered):
                reason = ("the answer does not have the shape the question "
                          "asked (%s)" % _as.asked_kind(query))
        except Exception:
            _fell_back()
            pass
    plan = None
    composed_error = ""
    if on("compose") and not reason:
        try:
            from . import answer_plan
            plan = answer_plan.compose(query, rendered, span_text=span_text,
                                       ledger=_ledger(docs))
        except Exception as why:
            _fell_back()
            plan = None
            composed_error = str(why)[:120]
        if plan is not None:
            if plan.status == "replace":
                rendered = plan.value
            elif plan.status == "abstain":
                reason = plan.reason or "the answer is not an answer"
                rendered = plan.value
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
            "candidates": [
                {"source": f.source_id, "value": f.value[:MAX_VALUE],
                 "score": round(float(f.score or 0.0), 3),
                 "verified": bool(
                     (ctx.verification.get(f.source_id) or {}).get("ok"))}
                for f in ctx.fields[:6]],
            "verdict": "abstain" if reason else (
                "render" if rendered != value else "answer"),
            "reason": reason,
            "before": str(value)[:160],
            "after": str(rendered)[:160],
        }
        if plan is not None:
            trace["compose"] = plan.trace
        elif on("compose") and composed_error:
            trace["compose"] = {"verdict": "unavailable",
                                "reason": composed_error}
        if on("trace"):
            try:
                from . import fused_decode
                fused_decode.note_proposal(rendered, ctx)
            except Exception:
                _fell_back()
                pass
    if reason:
        return Decision("abstain", reason, reason, trace)
    return Decision("answer", rendered, "", trace)
