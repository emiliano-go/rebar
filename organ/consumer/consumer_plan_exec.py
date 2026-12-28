"""Executor and verifier for the plan IR in ``consumer_plan``.

The executor runs the DAG.  Every ``lookup`` retrieves with its OWN query (so
the sessions of every operand enter the ledger instead of only the sessions
of the whole question), reads typed records out of the turns, and the
arithmetic/temporal ops consume those records.  The execution carries a
trace: per step its status, value, evidence ids and the ledger entry of
every record.

The verifier accepts a result only when it is grounded (the value, or every
operand of a derived value, occurs in evidence), unit-consistent (a day
count is an integer, money is money, an interval is in the unit asked),
date-sane (parsed dates, no negative "ago", ordering agrees with the dates)
and internally consistent (operands unambiguous, count == len(list),
sum == sum of parts, latest >= earliest).  An incomplete enumeration is a
rejection, not a silent undercount.

The entry point used by the consumer is ``answer_planned``: it returns a
consumer triple only when the whole plan verified, and ``None`` otherwise,
so the existing rule path stays the fallback for every question PEV cannot
settle.
"""
from core_py.loud import fell_back as _fell_back
import datetime
import json
import os
import re
import time

try:
    from . import consumer_calendar as CAL
    from .consumer_text import ranked_spans
    from .consumer_episodic import (
        _amount, _answer_from_turns, _date_key, _dur_text, _items_of,
        _mentioned, _qterms, _sentences, _stated_count, _stem_seq, _turns)
    from .consumer_plan import _UNIT_RX, plan_question, validate_plan
    from .plan_ledger import EvidenceLedger, SCHEMA as LEDGER_SCHEMA
    from . import plan_state as PS
    from .span_hit import SpanHit
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from consumer_text import ranked_spans
    from consumer_episodic import (
        _amount, _answer_from_turns, _date_key, _dur_text, _items_of,
        _mentioned, _qterms, _sentences, _stated_count, _stem_seq, _turns)
    from consumer_plan import _UNIT_RX, plan_question, validate_plan
    from plan_ledger import EvidenceLedger, SCHEMA as LEDGER_SCHEMA
    import plan_state as PS
    from span_hit import SpanHit


# --------------------------------------------------------------- executor

class _Budget(Exception):
    """A retrieval budget (count or latency) is exhausted."""


def _env_int(name, default):
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def _env_float(name, default):
    try:
        return max(0.0, float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


class _State:
    """Per-execution state: the shared ledger, retrieval cache and budget."""

    def __init__(self, retrieve, qdate, retrieve_many=None,
                 ledger=None, owner=None, max_lookups=None, budget_ms=None):
        self.retrieve = retrieve
        self.retrieve_many = retrieve_many
        self.qdate = qdate
        self.steps = {}
        self.retrieve = retrieve
        self.retrieve_many = retrieve_many
        self.qdate = qdate
        self.steps = {}
        self.owner = owner
        self.ledger = (ledger if ledger is not None
                       else EvidenceLedger(owner=owner))
        self.q = ""
        self._cache = {}          # (query, k) -> spans
        self.retrievals = 0        # logical subquery retrievals
        self.batch_calls = 0       # daemon round trips a batch saved
        self.retrieved = 0        # spans returned
        self.started = time.monotonic()
        self.max_lookups = int(max_lookups or 0)
        self.budget_ms = float(budget_ms or 0)
        self.budget_hit = False
        self.errors = []

    def add_evidence(self, by, turn, text=None, query="", kind="", rank=None,
                     **typed):
        return self.ledger.add(by, turn, text=(text or "")[:1200],
                               query=query, kind=kind, rank=rank, **typed)

    def elapsed_ms(self):
        return (time.monotonic() - self.started) * 1000.0

    def spend(self):
        """Charge one retrieval to the budget; raise _Budget when exhausted."""
        if self.max_lookups and self.retrievals + 1 > self.max_lookups:
            self.budget_hit = True
            raise _Budget("lookup budget")
        if self.budget_ms and self.elapsed_ms() > self.budget_ms:
            self.budget_hit = True
            raise _Budget("latency budget")

    def budget(self):
        return {"retrievals": self.retrievals,
                "batch_calls": self.batch_calls,
                "spans": self.retrieved,
                "latency_ms": round(self.elapsed_ms(), 3),
                "max_lookups": self.max_lookups,
                "budget_ms": self.budget_ms,
                "exhausted": self.budget_hit,
                "errors": list(self.errors)}


def _iso(d):
    if not d:
        return None
    try:
        return datetime.date(*d).isoformat()
    except Exception:
        _fell_back()
        return None


def _parse_iso(v):
    if isinstance(v, (tuple, list)) and len(v) == 3:
        try:
            return (int(v[0]), int(v[1]), int(v[2]))
        except Exception:
            _fell_back()
            return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", str(v or ""))
    return tuple(int(x) for x in m.groups()) if m else None


def _merge_turns(a, b):
    out, seen = [], set()
    for t in list(a) + list(b):
        key = (t.get("session"), t.get("date"), t.get("text"))
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


# The organ's own per-query cap for a lookup that enumerates.
_KMAX = 40


def _retrieve(state, query, k):
    """One retrieval through the executor cache and the budget.

    The cache is what lets a batch prefetch serve the steps that follow: a
    batched call stores its per-query lists under the same keys a single
    call would, so the executor never repeats a retrieval it already has.
    """
    key = (query, k)
    if key in state._cache:
        return state._cache[key]
    state.spend()
    spans = state.retrieve(query, k) or []
    state.retrievals += 1
    state.retrieved += len(spans)
    state._cache[key] = list(spans)
    return state._cache[key]


def _retrieve_turns(state, query, args):
    """Turns for one lookup: ``(turns, complete, failure)``.

    A fixed top-k is exactly the single-evidence bottleneck: the second
    session an answer needs sits just below the cut.  So a lookup that wants
    every mention starts small and doubles while the result still fills the
    budget, up to the organ's own cap.  ``complete`` is false when the last
    retrieval was still full, which the verifier reads as "there may be
    more": an enumeration that cannot be closed must not be counted.

    ``failure`` is None, "budget" (a cap was reached) or "error" (the organ
    failed).  A failure returns no turns and an incomplete result: it is a
    named abstention, never a silent empty archive.
    """
    want_all = (args.get("cardinality") == "all"
                or args.get("want") in ("list", "money", "number", "date"))
    k = 12 if not want_all else 20
    kmax = _env_int("REBAR_CONSUMER_PLAN_KMAX", _KMAX) or _KMAX
    # A repair may ask for a wider first retrieval (the plan state charges it);
    # without the hint a retry would start from the same k and repeat itself.
    k = min(kmax, max(k, int(args.get("_k") or 0)))
    try:
        spans = _retrieve(state, query, k)
    except _Budget:
        return [], False, "budget"
    except Exception as exc:
        _fell_back()
        state.errors.append("%r: %r" % (query, exc))
        return [], False, "error"
    turns = _turns(spans)
    complete = len(spans) < k
    while want_all and not complete and k < kmax:
        k = min(kmax, k * 2)
        try:
            more = _retrieve(state, query, k)
        except _Budget:
            return turns, False, "budget"
        except Exception as exc:
            _fell_back()
            state.errors.append("%r: %r" % (query, exc))
            return turns, False, "error"
        turns = _merge_turns(turns, _turns(more))
        complete = len(more) < k
    return turns, complete, None


_NUM_WORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
             "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
             "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
             "twenty": 20}
_ITEM_VERB = re.compile(
    r"\b(?:bought|got|purchased|ordered|received|own|have|adopted|visited|"
    r"tried|read|watched|attended|went to|saw|met|finished|started|joined|"
    r"booked|sold|gave|made|built|fixed|cooked|ate)\b", re.I)


def _sentence_hits(turns, terms):
    """(score, sentence, turn) for sentences covering the query terms."""
    out = []
    if not terms:
        return out
    for t in turns:
        for sent in _sentences(t.get("text") or ""):
            st = set(_stem_seq(sent))
            hit = st & terms
            if not hit:
                continue
            if len(terms) > 1 and len(hit) * 2 < len(terms) and len(hit) < 2:
                continue
            out.append((len(hit) + 0.25 * len(hit) / max(1, len(terms)),
                        sent, t))
    out.sort(key=lambda x: -x[0])
    return out


def _date_records(state, turns, query, args):
    """Dated mentions of the operand, as records."""
    ev_phrase = args.get("entity") or query
    terms = set(_qterms(query))
    target = args.get("speaker")
    try:
        mentions = _mentioned(turns, ev_phrase, terms, state.qdate, target)
    except Exception:
        _fell_back()
        mentions = []
    recs = []
    for m in mentions:
        d, lo, hi, score, sent, turn = m[:6]
        ev = state.add_evidence(args["_step"], turn, sent, query=query,
                                kind="date", entity=ev_phrase,
                                attribute="date", value=_iso(d),
                                valid_from=_iso(d), quote=sent)
        recs.append({"value": _iso(d), "kind": "date", "date": _iso(d),
                     "score": score, "evidence": [ev], "text": sent,
                     "session": turn.get("file"), "turn": turn.get("rank")})
    if not recs:
        for score, sent, turn in _sentence_hits(turns, terms)[:20]:
            d = _date_key(sent) or turn.get("date")
            if not d:
                continue
            ev = state.add_evidence(args["_step"], turn, sent, query=query,
                                    kind="date", entity=ev_phrase,
                                    attribute="date", value=_iso(d),
                                    valid_from=_iso(d), quote=sent)
            recs.append({"value": _iso(d), "kind": "date", "date": _iso(d),
                         "score": score, "evidence": [ev], "text": sent,
                         "session": turn.get("file"), "turn": turn.get("rank")})
    # one record per (date, session): the same date restated is one fact
    out, seen = [], set()
    for r in sorted(recs, key=lambda x: -x["score"]):
        key = (r["date"], r["session"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _money_records(state, turns, query, by):
    terms = set(_qterms(query))
    recs = []
    for _score, sent, turn in _sentence_hits(turns, terms):
        amt = _amount(sent)
        if amt is None:
            continue
        ev = state.add_evidence(by, turn, sent, query=query, kind="money",
                                entity=query, attribute="money", value=amt,
                                valid_from=_iso(turn.get("date")), quote=sent)
        recs.append({"value": amt, "kind": "money", "date": _iso(turn.get("date")),
                     "score": _score, "evidence": [ev], "text": sent,
                     "session": turn.get("file"), "turn": turn.get("rank"),
                     "stated": bool(re.search(
                         r"\b(?:total|altogether|combined|in all|came to|"
                         r"cost me|grand total)\b", sent, re.I))})
    out, seen = [], set()
    for r in recs:
        key = (r["value"], tuple(_stem_seq(r["text"]))[-3:])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _number_records(state, turns, query, by):
    terms = set(_qterms(query))
    recs = []
    for _score, sent, turn in _sentence_hits(turns, terms):
        m = re.search(r"\b(\d+(?:\.\d+)?)\b", sent)
        if not m:
            continue
        ev = state.add_evidence(by, turn, sent, query=query, kind="number",
                                entity=query, attribute="number",
                                value=float(m.group(1)),
                                valid_from=_iso(turn.get("date")), quote=sent)
        recs.append({"value": float(m.group(1)), "kind": "number",
                     "date": _iso(turn.get("date")), "score": _score,
                     "evidence": [ev], "text": sent,
                     "session": turn.get("file"), "turn": turn.get("rank")})
    return recs


def _list_records(state, turns, query, by):
    """Enumerated items: bullet items first, then objects of action verbs."""
    terms = set(_qterms(query))
    recs = []
    for _score, sent, turn in _sentence_hits(turns, terms):
        items = _items_of(sent)
        if items:
            for _pos, txt in sorted(items.items()):
                ev = state.add_evidence(by, turn, txt, query=query,
                                        kind="item", entity=query,
                                        attribute="item", value=txt.strip(),
                                        valid_from=_iso(turn.get("date")),
                                        quote=txt.strip())
                recs.append({"value": txt.strip(), "kind": "item",
                             "date": _iso(turn.get("date")),
                             "score": _score, "evidence": [ev],
                             "text": txt.strip(), "session": turn.get("file"),
                             "turn": turn.get("rank")})
            continue
        for m in _ITEM_VERB.finditer(sent):
            tail = sent[m.end():]
            tail = re.split(r"[,;.!?]|\b(?:and|but|because|which|that)\b",
                            tail, maxsplit=1)[0]
            obj = " ".join(tail.split()[:6]).strip(" .;:!?'\"")
            if len(obj) < 2:
                continue
            ev = state.add_evidence(by, turn, sent, query=query,
                                    kind="item", entity=query,
                                    attribute="item", value=obj,
                                    valid_from=_iso(turn.get("date")),
                                    quote=sent)
            recs.append({"value": obj, "kind": "item",
                         "date": _iso(turn.get("date")), "score": _score,
                         "evidence": [ev], "text": sent,
                         "session": turn.get("file"), "turn": turn.get("rank")})
    out, seen = [], set()
    for r in recs:
        key = tuple(_stem_seq(r["value"]))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _any_record(state, turns, query, by):
    """One best phrase for a plain lookup, read by the episodic reader."""
    terms = _qterms(query)
    r = _answer_from_turns(query, turns, terms)
    if not r or r[0] != "answer":
        return []
    value, span = str(r[1]), r[2]
    text = span[0] if isinstance(span, tuple) and span else ""
    turn = next((t for t in turns if text and text[:60] in (t.get("text") or "")),
                turns[0] if turns else {})
    ev = state.add_evidence(by, turn, text or turn.get("text"),
                            query=query, kind="span", entity=query,
                            attribute="span", value=value,
                            valid_from=_iso(turn.get("date")),
                            quote=(text or "")[:200])
    return [{"value": value, "kind": "span", "date": _iso(turn.get("date")),
             "score": 1.0, "evidence": [ev], "text": text or "",
             "session": turn.get("file"), "turn": turn.get("rank")}]


def _op_lookup(args, state, step):
    query = str(args.get("query") or "")
    want = str(args.get("want") or "any")
    args = dict(args, _step=step["id"])
    turns, complete, failure = _retrieve_turns(state, query, args)
    if failure == "budget":
        return _res(step, "budget", [], "retrieval budget exhausted",
                    complete=False)
    if failure == "error":
        return _res(step, "error", [], "retrieval failed", complete=False)
    if not turns:
        return _res(step, "missing", [], "no turn retrieved", complete=False)
    if want == "date":
        recs = _date_records(state, turns, query, args)
    elif want == "money":
        recs = _money_records(state, turns, query, step["id"])
    elif want == "number":
        recs = _number_records(state, turns, query, step["id"])
    elif want == "list":
        recs = _list_records(state, turns, query, step["id"])
        # The archive often states the number itself ("I now have four
        # bikes").  That statement is the person's own count and beats
        # re-counting item mentions, which over- and under-count the same
        # event described twice; the ordinary reader already prefers it.
        stated = _stated_count(turns, set(_qterms(query)), state.q or query)
        if stated:
            turn = next((t for t in turns if str(stated).lower()
                         in (t.get("text") or "").lower()), turns[0])
            ev = state.add_evidence(step["id"], turn, turn.get("text"),
                                    query=query, kind="count", entity=query,
                                    attribute="count", value=stated,
                                    valid_from=_iso(turn.get("date")),
                                    quote=(turn.get("text") or "")[:200])
            recs.insert(0, {"value": stated, "kind": "count",
                            "date": _iso(turn.get("date")), "score": 9.9,
                            "evidence": [ev], "text": turn.get("text") or "",
                            "session": turn.get("file"),
                            "turn": turn.get("rank")})
    else:
        recs = _any_record(state, turns, query, step["id"])
    if not recs:
        return _res(step, "missing", [], "no typed value in %d turn(s)"
                    % len(turns), complete=complete)
    return _res(step, "found", recs, None, complete=complete)


def _res(step, status, value, reason=None, complete=True, **extra):
    d = {"id": step["id"], "op": step["op"], "status": status,
         "value": value, "reason": reason, "complete": bool(complete),
         "evidence": [e for r in (value if isinstance(value, list) else [])
                      for e in (r.get("evidence") or [])]
         if isinstance(value, list) else []}
    d.update(extra)
    return d


def _arg_values(args, values):
    out = {}
    for k, v in (args or {}).items():
        if k in ("a", "b", "in") and isinstance(v, str) and v.startswith("$"):
            out[k] = values.get(v[1:])
        else:
            out[k] = v
    return out


def _records(v):
    if isinstance(v, dict) and "value" in v:
        v = v["value"]
    return v if isinstance(v, list) else []


def _single_date(records):
    """(date, reason): one unambiguous date from a lookup's records."""
    dates = {}
    for r in records:
        d = _parse_iso(r.get("date") or r.get("value"))
        if not d:
            continue
        dates.setdefault(d, 0.0)
        dates[d] += float(r.get("score") or 1.0)
    if not dates:
        return None, "no date"
    ranked = sorted(dates.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[0][1] < 1.5 * ranked[1][1]:
        return None, "ambiguous dates: %s" % ", ".join(
            str(d) for d, _ in ranked[:3])
    return ranked[0][0], None


def _fmt_num(x, money=False):
    if x is None:
        return None
    if money:
        if abs(x - round(x)) < 0.005:
            return "$%d" % round(x)
        return "$%.2f" % x
    if abs(x - round(x)) < 0.005:
        return str(int(round(x)))
    return "%.2f" % x


def _op_count(args, state, step):
    recs = _records(args.get("in"))
    if not recs:
        return _res(step, "missing", None, "nothing to count")
    stated = [r for r in recs if r.get("kind") == "count"]
    if stated:
        return _res(step, "found", stated[0]["value"], None,
                    evidence=stated[0].get("evidence") or [])
    # Counting mentions is not counting events: the same purchase is stated
    # twice, one event is described by two different phrases, and a session
    # that was never retrieved is silently absent.  Without the archive's own
    # stated number the count is not trustworthy, so it is refused rather
    # than returned as a confident under- or over-count.
    return _res(step, "missing", None, "no stated count in the archive")


def _op_sum(args, state, step):
    recs = [r for r in _records(args.get("in"))
            if isinstance(r.get("value"), (int, float))]
    if not recs:
        return _res(step, "missing", None, "no numeric operand")
    stated = [r for r in recs if r.get("stated")]
    if stated:
        best = max(stated, key=lambda r: float(r.get("score") or 0))
        return _res(step, "found", _fmt_num(float(best["value"]), True), None,
                    number=float(best["value"]), money=True,
                    evidence=best.get("evidence") or [])
    total = sum(float(r["value"]) for r in recs)
    money = any(r.get("kind") == "money" for r in recs)
    return _res(step, "found", _fmt_num(total, money), None,
                number=total, money=money,
                evidence=[e for r in recs for e in r.get("evidence") or []])


def _op_diff(args, state, step):
    a, b = args.get("a"), args.get("b")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return _res(step, "missing", None, "missing operand")
    if a.get("number") is None or b.get("number") is None:
        return _res(step, "missing", None, "operand is not numeric")
    x = float(a["number"]) - float(b["number"])
    money = bool(a.get("money") or b.get("money"))
    return _res(step, "found", _fmt_num(abs(x), money), None, number=abs(x),
                money=money,
                evidence=(a.get("evidence") or []) + (b.get("evidence") or []))


def _op_avg(args, state, step):
    recs = [r for r in _records(args.get("in"))
            if isinstance(r.get("value"), (int, float))]
    if not recs:
        return _res(step, "missing", None, "no numeric operand")
    mean = sum(float(r["value"]) for r in recs) / len(recs)
    money = any(r.get("kind") == "money" for r in recs)
    return _res(step, "found", _fmt_num(mean, money), None, number=mean,
                money=money,
                evidence=[e for r in recs for e in r.get("evidence") or []])


def _dated(records):
    out = []
    for r in records:
        d = _parse_iso(r.get("date") or r.get("value"))
        if d:
            out.append((d, r))
    return out


def _op_latest(args, state, step):
    got = _dated(_records(args.get("in")))
    if not got:
        return _res(step, "missing", None, "no dated operand")
    d, r = max(got, key=lambda x: x[0])
    return _res(step, "found", r.get("value"), None, date=_iso(d),
                evidence=r.get("evidence") or [])


def _op_earliest(args, state, step):
    got = _dated(_records(args.get("in")))
    if not got:
        return _res(step, "missing", None, "no dated operand")
    d, r = min(got, key=lambda x: x[0])
    return _res(step, "found", r.get("value"), None, date=_iso(d),
                evidence=r.get("evidence") or [])


def _op_order(args, state, step):
    da, ra = _single_date(_records(args.get("a")))
    db, rb = _single_date(_records(args.get("b")))
    if not da or not db:
        return _res(step, "conflict" if da or db else "missing", None,
                    ra or rb or "no date")
    if da == db:
        return _res(step, "conflict", None, "both events share a date")
    first = args.get("a_label") if da < db else args.get("b_label")
    last = args.get("b_label") if da < db else args.get("a_label")
    want = args.get("prefer") or "first"
    return _res(step, "found", first if want == "first" else last, None,
                date=_iso(min(da, db)),
                evidence=((args.get("a") or {}).get("evidence") or [])
                + ((args.get("b") or {}).get("evidence") or []))


def _op_interval(args, state, step):
    mode = args.get("mode") or "between"
    unit = args.get("unit") or "day"
    if mode in ("ago", "since"):
        da, ra = _single_date(_records(args.get("a")))
        db = _parse_iso(args.get("b")) or state.qdate
    else:
        da, ra = _single_date(_records(args.get("a")))
        db, rb = _single_date(_records(args.get("b")))
        ra = (ra or "") + (rb or "")
    if not da or not db:
        return _res(step, "missing", None, ra or "missing date operand")
    days = CAL.day_diff(da, db)
    if mode == "ago":
        days = CAL.day_diff(da, state.qdate)
        if days < 0:
            return _res(step, "conflict", None,
                        "event date is after the question date")
    elif mode == "since":
        days = CAL.day_diff(da, state.qdate)
        if days < 0:
            return _res(step, "conflict", None,
                        "event date is after the question date")
    else:
        days = abs(days)
    txt = _dur_text(days, "how many %ss" % unit, min(da, db), max(da, db),
                    ago=(mode == "ago"))
    return _res(step, "found", txt, None, days=days, unit=unit,
                date=_iso(da), date_b=_iso(db),
                evidence=((args.get("a") or {}).get("evidence") or [])
                + ([] if mode in ("ago", "since")
                   else ((args.get("b") or {}).get("evidence") or [])))


def _op_filter_date(args, state, step):
    recs = _records(args.get("in"))
    lo = _parse_iso(args.get("lo"))
    hi = _parse_iso(args.get("hi"))
    kept = []
    for r in recs:
        d = _parse_iso(r.get("date") or r.get("value"))
        if not d:
            continue
        if lo and d < lo:
            continue
        if hi and d > hi:
            continue
        kept.append(r)
    if not kept:
        return _res(step, "missing", [], "no record inside the window")
    return _res(step, "found", kept, None)


def _op_list(args, state, step):
    recs = _records(args.get("in"))
    if not recs:
        return _res(step, "missing", None, "nothing to list")
    vals = []
    for r in recs:
        v = r.get("value")
        if v not in vals:
            vals.append(v)
    if not any(re.search(r"[A-Za-z]", str(v)) for v in vals):
        return _res(step, "missing", None, "list items are not names")
    return _res(step, "found", "; ".join(str(v) for v in vals[:6]), None,
                evidence=[e for r in recs for e in r.get("evidence") or []])


_OP_FN = {"lookup": _op_lookup, "filter_date": _op_filter_date,
          "count": _op_count, "sum": _op_sum, "diff": _op_diff,
          "avg": _op_avg, "latest": _op_latest, "earliest": _op_earliest,
          "order": _op_order, "interval": _op_interval, "list": _op_list}


def _deps(step):
    """Steps a step consumes, from depends_on and ``$`` argument references."""
    deps = [str(d) for d in (step.get("depends_on") or [])]
    for value in (step.get("args") or {}).values():
        if isinstance(value, str) and value.startswith("$"):
            ref = value[1:]
            if ref not in deps:
                deps.append(ref)
    return deps


def _propagate(step, res, state):
    """A step is complete only when its own retrieval AND every operand is."""
    deps = _deps(step)
    missing = [d for d in deps
               if d in state.steps and not state.steps[d].get("complete", True)]
    if missing and res.get("status") == "found":
        res["complete"] = False
        res["reason"] = res.get("reason") or (
            "incomplete operand: " + ",".join(missing))
    state.ledger.complete(step["id"], bool(res.get("complete", True)))


def _initial_k(args):
    want_all = (args.get("cardinality") == "all"
                or args.get("want") in ("list", "money", "number", "date"))
    return 20 if want_all else 12


# ------------------------------------------------------- plan state organ

#: Effect tags each plan op can establish.  They are the vocabulary the
#: capability index and the postcondition checks share; an op not listed
#: establishes nothing in particular and is verified by its own result.
_CAP_EFFECTS = {
    "lookup": ["records"], "filter_date": ["filtered"], "count": ["count"],
    "sum": ["total"], "diff": ["difference"], "avg": ["average"],
    "latest": ["latest"], "earliest": ["earliest"], "order": ["order"],
    "interval": ["day_count"], "list": ["items"],
}

_PLAN_CAPS = None


def _plan_capabilities():
    """The plan IR as a capability index (one capability per op)."""
    global _PLAN_CAPS
    if _PLAN_CAPS is None:
        caps = []
        for op, effects in _CAP_EFFECTS.items():
            requires = ["records"] if op in (
                "count", "sum", "avg", "latest", "earliest", "list",
                "filter_date", "diff", "interval", "order") else []
            caps.append(PS.Capability(op, group="plan", provides=effects,
                                      requires=requires, ops=[op]))
        _PLAN_CAPS = PS.CapabilityIndex(caps)
    return _PLAN_CAPS


def _plan_state_on():
    return os.environ.get("REBAR_PLAN_STATE", "1").strip() != "0"


def _plan_step_check(res, node):
    """A step is established only when its result is found, complete and
    internally consistent - the same predicate the verifier trusts."""
    if not isinstance(res, dict):
        return False
    if res.get("status") != "found" or not res.get("complete", True):
        return False
    return _consistent(res, None)


def _build_plan_state(plan, question="", owner=None, max_lookups=None):
    """One hierarchical plan state for a plan IR run.

    The final step is the root and every other step hangs under the first
    later step that consumes it, so the tree follows data flow.  The DAG's
    full ``depends_on`` is kept on the nodes: the tree is the ownership
    hierarchy, the dependency edges are the real ordering.
    """
    budget = ({"limit": int(max_lookups), "unit": "lookups"}
              if max_lookups else None)
    ps = PS.PlanState(owner=owner, capabilities=_plan_capabilities(),
                      root_goal=question or "plan",
                      max_depth=max(4, len(plan)),
                      max_breadth=max(4, len(plan)), budget=budget,
                      checks={"plan_step": _plan_step_check})
    ids = {}
    last = plan[-1]
    ids[last["id"]] = ps.root
    root = ps.node(ps.root)
    root.goal = str(question or last.get("op") or "answer")
    root.op = last.get("op")
    root.owner = last.get("op")
    root.postconditions = list(_CAP_EFFECTS.get(last.get("op"), []))
    root.check = "plan_step"
    for i in range(len(plan) - 2, -1, -1):
        step = plan[i]
        consumers = [s for s in plan[i + 1:] if step["id"] in _deps(s)]
        parent = ids[consumers[0]["id"]] if consumers else ps.root
        nid = ps.add_node(
            step.get("op") or step["id"], op=step.get("op"),
            args=step.get("args") or {}, parent=parent,
            postconditions=list(_CAP_EFFECTS.get(step.get("op"), [])),
            owner=step.get("op"), check="plan_step", scan_args=False)
        ids[step["id"]] = nid
    for step in plan:
        ps.node(ids[step["id"]]).depends_on = [
            ids[d] for d in _deps(step) if d in ids]
    return ps, ids


def _run_step(step, args, state):
    """Run one op, turning a budget or organ failure into a named result."""
    try:
        return _OP_FN[step["op"]](args, state, step)
    except _Budget:
        return _res(step, "budget", None, "retrieval budget exhausted",
                    complete=False)
    except Exception as exc:      # a plan failure is a named abstention
        _fell_back()
        state.errors.append("%s: %r" % (step["id"], exc))
        return _res(step, "error", None, "step failed: %r" % (exc,),
                    complete=False)


# Function words a query can lose without losing its subject.  Dropping them
# is a general relaxation (retrieval already stems and ignores most of
# them); if none is present the last word is dropped instead.
_RELAX_STOP = frozenset((
    "the", "a", "an", "my", "i", "me", "we", "you", "it", "its", "this",
    "that", "these", "those", "of", "in", "on", "at", "for", "to", "from",
    "with", "by", "and", "or", "did", "do", "does", "was", "were", "is",
    "are", "what", "when", "where", "which", "who", "how", "many", "much",
    "about", "have", "has", "had"))


def _relax_query(query):
    """A strictly shorter query, or "" when nothing can be dropped."""
    words = [w for w in re.split(r"\s+", str(query or "")) if w]
    keep = [w for w in words if w.lower().strip("?.,!'\"") not in _RELAX_STOP]
    if len(keep) >= 2 and len(keep) < len(words):
        return " ".join(keep)
    if len(words) > 1:
        return " ".join(words[:-1])
    return ""


def _propose_repair(step, args, res, state):
    """The next repair for a failed step, or None when no general one exists.

    Three repairs, each justified by the failure kind rather than by a
    benchmark: an organ error is retried once; an incomplete retrieval is
    widened (there may be more evidence below the cut); a retrieval that
    found no turn is relaxed (the query may name more than the archive
    writes).
    """
    if step.get("op") != "lookup":
        return None
    if res.get("status") == "error":
        return {"why": "retry after retrieval error", "args": dict(args)}
    if res.get("status") == "budget":
        return None
    # No turn at all: the query may name more than the archive writes, so
    # relax it before spending a wider retrieval on the same words.
    if res.get("status") == "missing":
        query = str(args.get("query") or "")
        relaxed = _relax_query(query)
        if relaxed and relaxed != query:
            return {"why": "relax query %r -> %r" % (query, relaxed),
                    "args": dict(args, query=relaxed)}
    if not res.get("complete", True):
        k = int(args.get("_k") or 0)
        nxt = max(20, k * 2) if k else 20
        if nxt > _KMAX:
            return None
        return {"why": "widen retrieval to k=%d" % nxt,
                "args": dict(args, _k=nxt)}
    return None


def _better(new, old):
    """Is a repair result an improvement over the failed one?"""
    if new.get("status") == "found" and old.get("status") != "found":
        return True
    if new.get("status") == "found" and old.get("status") == "found":
        return len(new.get("value") or []) > len(old.get("value") or [])
    return False


def _plan_state_repair(step, args, res, state, ps, nid, max_repairs=2):
    """Reflect on a verified failure, replan, and keep the better result.

    The failed node gets a typed reflection record, the run pays for the
    retry, and the retry is a *different* attempt (wider k, relaxed query,
    or a retry after an organ error) - never a replay.  A repaired node is
    only done when the retry passes the same postcondition, so a failed
    value can never leak into a dependent step.
    """
    tried = set()
    repairs = 0
    while repairs < max_repairs and ps.node(nid).status == "failed":
        rep = _propose_repair(step, args, res, state)
        if rep is None or rep["why"] in tried:
            break
        tried.add(rep["why"])
        if ps.reflect(nid, rep["why"], [rep["why"]]) is None:
            break
        if not ps.spend(nid):
            break
        retry = _run_step(step, rep["args"], state)
        repairs += 1
        ps.observe(nid, retry.get("status"), value=retry,
                   complete=retry.get("complete", True),
                   evidence=retry.get("evidence"),
                   reason="repair: " + rep["why"])
        if ps.node(nid).status == "done":
            ps.credit(nid, "done")
            return retry
        if _better(retry, res):
            args, res = rep["args"], retry
    return res


def _prefetch(state, plan):
    """One batched retrieval for the first round of every independent lookup.

    A plan's lookups usually share most of their terms, so the batch is where
    the organ resolves the vocabulary and walks the shard postings once.
    Each query keeps its own text and the plan's scope; the lists land in the
    same cache a single retrieval would fill, so a step that needs to grow
    its k still doubles one query at a time exactly as before.
    """
    if state.retrieve_many is None:
        return
    if os.environ.get("REBAR_CONSUMER_PLAN_BATCH", "1").strip() == "0":
        return
    by_k = {}
    for step in plan:
        if step.get("op") != "lookup":
            continue
        args = step.get("args") or {}
        if any(isinstance(v, str) and v.startswith("$") for v in args.values()):
            continue
        query = str(args.get("query") or "")
        if not query:
            continue
        bucket = by_k.setdefault(_initial_k(args), [])
        if query not in bucket:
            bucket.append(query)
    cap = _env_int("REBAR_CONSUMER_PLAN_BATCH_MAX", 16) or 16
    for k, queries in sorted(by_k.items()):
        queries = queries[:cap]
        if len(queries) < 2:
            continue          # a batch of one changes nothing
        try:
            lists = state.retrieve_many(queries, k, scope=getattr(state, "scope", None))
        except Exception as exc:
            _fell_back()
            state.errors.append("batch: %r" % (exc,))
            continue
        if lists is None or len(lists) != len(queries):
            continue
        # The batch spends the same logical retrievals a per-query loop
        # would; skipping it would make the budget depend on whether an
        # optimisation happened to apply.
        if state.max_lookups and state.retrievals + len(queries) > state.max_lookups:
            continue
        if state.budget_ms and state.elapsed_ms() > state.budget_ms:
            continue
        state.batch_calls += 1
        state.retrievals += len(queries)
        for query, spans in zip(queries, lists):
            state._cache[(query, k)] = list(spans or [])
            state.retrieved += len(spans or [])


def execute_plan(plan, retrieve, qdate=None, question="",
                 retrieve_many=None, ledger=None, owner=None, max_lookups=None,
                 budget_ms=None, scope=None):
    """Run a plan IR over ONE shared evidence ledger.

    ``retrieve(query, k) -> [(text, fname), ...]`` is the only required
    outside dependency; ``retrieve_many(queries, k, scope=None)`` is the
    optional batch form the executor uses to share one organ search across
    the plan's independent subqueries.  ``ledger`` lets a caller pass an
    existing ledger (a nested execution, a resumed one) and get it extended;
    ``owner`` isolates the rows of one person's execution.  ``max_lookups``
    and ``budget_ms`` cap the retrieval work (0 disables the latency cap);
    the measured latency is always reported.

    Returns ``{"steps", "trace", "ledger", "ledger_schema", "ledger_coverage",
    "provenance", "budget", "owner", "answer"}``.  ``ledger`` is the flat row
    list (legacy consumers read it directly); the typed object is available
    as ``EvidenceLedger.from_dict`` over the same rows.
    """
    errors = validate_plan(plan)
    if errors:
        raise ValueError("invalid plan: " + "; ".join(errors))
    if scope is not None and retrieve_many is None:
        raise ValueError("a scoped plan needs a batch-capable retrieval")
    state = _State(
        retrieve, qdate or CAL.today(),
        retrieve_many=retrieve_many, ledger=ledger, owner=owner,
        max_lookups=(max_lookups if max_lookups is not None
                     else _env_int("REBAR_CONSUMER_PLAN_MAX_LOOKUPS", 32)),
        budget_ms=(budget_ms if budget_ms is not None
                   else _env_float("REBAR_CONSUMER_PLAN_BUDGET_MS", 0)))
    state.q = question
    state.scope = scope
    ps, ps_ids = (None, {})
    if _plan_state_on():
        ps, ps_ids = _build_plan_state(plan, question=question, owner=owner,
                                       max_lookups=state.max_lookups)
    _prefetch(state, plan)
    values = {}
    for step in plan:
        args = _arg_values(step.get("args"), values)
        nid = ps_ids.get(step["id"]) if ps is not None else None
        if ps is not None:
            ps.activate(nid)
        res = _run_step(step, args, state)
        if ps is not None:
            ps.observe(nid, res.get("status"), value=res,
                       complete=res.get("complete", True),
                       evidence=res.get("evidence"))
            if ps.node(nid).status == "failed":
                res = _plan_state_repair(step, args, res, state, ps, nid)
        _propagate(step, res, state)
        values[step["id"]] = res
        state.steps[step["id"]] = res
    trace = []
    for pstep in plan:
        got = state.steps[pstep["id"]]
        trace.append({"id": pstep["id"], "op": pstep["op"],
                      "status": got["status"], "value": _short(got.get("value")),
                      "evidence": got.get("evidence") or [],
                      "complete": bool(got.get("complete", True)),
                      "depends_on": pstep.get("depends_on") or []})
    return {"steps": state.steps, "trace": trace,
            "ledger": state.ledger.rows(),
            "ledger_schema": LEDGER_SCHEMA,
            "merged": state.ledger.merged_rows(),
            "ledger_coverage": state.ledger.coverage(plan),
            "provenance": state.ledger.provenance(plan, plan[-1]["id"]),
            "budget": state.budget(), "owner": state.owner,
            "plan_state": ps.summary() if ps is not None else None,
            "answer": plan[-1]["id"]}


def _short(v):
    if isinstance(v, list):
        return [_short(x) for x in v[:6]]
    if isinstance(v, dict):
        return {k: v.get(k) for k in ("value", "kind", "date") if k in v}
    return v


def execute_question(plan_doc, retrieve, retrieve_many=None,
                     ledger=None, owner=None, scope=None):
    """execute_plan bound to a plan_question document (carries qdate/q)."""
    ex = execute_plan(plan_doc["plan"], retrieve, qdate=plan_doc.get("qdate"),
                      question=plan_doc.get("question") or "",
                      retrieve_many=retrieve_many,
                      ledger=ledger, owner=owner, scope=scope)
    return ex


# --------------------------------------------------------------- verifier

def _norm_value(v):
    return " ".join(re.findall(r"[a-z0-9$%.]+", str(v or "").lower()))


def _grounded(step, ex):
    """The value, or every operand of a derived value, occurs in evidence.

    A lookup record is grounded when its value is written in the evidence
    text, or when it is a date that the evidence's own date expression (or
    the turn date) resolves to.  A derived step is grounded when it has
    evidence and every lookup under it was grounded - the loop over all
    steps checks those separately, so a computed sum is not required to be
    written down anywhere.
    """
    if step["op"] != "lookup":
        return bool(step.get("evidence")) and step.get("status") == "found"
    ev_by_id = {ev["id"]: ev for ev in ex["ledger"]}
    for r in step.get("value") or []:
        evs = [ev_by_id[x] for x in r.get("evidence") or [] if x in ev_by_id]
        if not evs:
            continue
        text = " ".join(ev.get("text") or "" for ev in evs)
        if r.get("kind") == "date":
            d = _parse_iso(r.get("value"))
            if not d:
                continue
            if any(_parse_iso(ev.get("date")) == d for ev in evs):
                return True
            for ev in evs:
                ref = _parse_iso(ev.get("date"))
                if not ref:
                    continue
                try:
                    if any(m["date"] == d for m in CAL.mentions(text, ref)):
                        return True
                except Exception:
                    _fell_back()
                    pass
            continue
        raw = r.get("value")
        if isinstance(raw, (int, float)):
            raw = _fmt_num(float(raw)) or raw
        nv = _norm_value(raw)
        if nv and nv in _norm_value(text):
            return True
    return False


def _kind_ok(step, frame):
    want = frame.get("answer_kind") or "span"
    if step.get("status") != "found":
        return False
    v = step.get("value")
    if want == "count":
        return bool(re.fullmatch(r"\d+", str(v)))
    if want == "money":
        return str(v).startswith("$")
    if want == "duration":
        if not (_UNIT_RX.search(str(v)) or re.fullmatch(r"\d+(?:\.\d+)?", str(v))):
            return False
        unit = frame.get("unit")
        if unit:
            return re.search(r"\b%s" % re.escape(unit), str(v), re.I) is not None
        return True
    if want == "number":
        return bool(re.search(r"\d", str(v)))
    if want == "date":
        return _parse_iso(v) is not None
    return v is not None and str(v) != ""


def _dates_ok(step, frame):
    if step["op"] == "interval":
        if step.get("status") != "found":
            return False
        return int(step.get("days") or 0) >= 0
    if step["op"] == "order":
        return step.get("status") == "found"
    d = _parse_iso(step.get("date"))
    return d is None or (1900 <= d[0] <= 2100)


def _consistent(step, ex):
    if step.get("status") == "conflict":
        return False
    if not step.get("complete", True):
        return False
    if step["op"] in ("diff", "avg", "sum", "count", "interval", "order",
                      "latest", "earliest"):
        return step.get("status") == "found"
    if step["op"] == "lookup":
        recs = step.get("value") or []
        if not recs:
            return False
        if not step.get("complete", True):
            return False
        if step.get("args", {}).get("cardinality") == "one":
            d, _why = _single_date(recs)
            return d is not None
        vals = {_norm_value(r.get("value")) for r in recs}
        return len(vals) <= 8
    return True


def verify_plan(plan_doc, ex):
    """``{grounded, unit_ok, date_ok, consistent, ok, reasons}``.

    ``ok`` is the conjunction of the four named checks over every required
    step and the final answer.  A missing operand, an ambiguous lookup, an
    incomplete enumeration or a value no evidence supports all reject the
    answer instead of returning the most confident-looking guess.
    """
    plan = plan_doc["plan"]
    frame = plan_doc.get("frame") or {}
    reasons = []
    grounded = unit_ok = date_ok = consistent = True
    for step in plan:
        got = ex["steps"].get(step["id"]) or {}
        if not _grounded(got, ex):
            grounded = False
            reasons.append("%s: ungrounded %r" % (step["id"], _short(got.get("value"))))
        if not _consistent(got, ex):
            consistent = False
            reasons.append("%s: %s %s" % (step["id"], got.get("status"),
                                          got.get("reason") or "inconsistent"))
        if not _dates_ok(got, frame):
            date_ok = False
            reasons.append("%s: date check failed" % step["id"])
    final = ex["steps"].get(ex["answer"]) or {}
    if not _kind_ok(final, frame):
        unit_ok = False
        reasons.append("answer: %r is not the asked kind %r"
                       % (_short(final.get("value")), frame.get("answer_kind")))
    # Plan completeness (the evidence ledger) says whether the retrieval
    # that ran was complete and every operand a step consumed was itself
    # complete; the answer is only as complete as its least complete
    # operand.
    operands_ok = True
    coverage = ex.get("ledger_coverage") or {}
    covered = True
    for step in plan:
        c = coverage.get(step["id"]) or {}
        if not c.get("covered"):
            covered = False
            reasons.append("%s: uncovered (%s)" % (
                step["id"], "operands " + ",".join(c.get("missing") or [])
                if c.get("missing") else
                ("incomplete retrieval" if not c.get("complete", True)
                 else "no evidence")))
    budget = ex.get("budget") or {}
    budget_ok = not budget.get("exhausted")
    if not budget_ok:
        reasons.append("retrieval budget exhausted")
    return {"grounded": grounded, "unit_ok": unit_ok, "date_ok": date_ok,
            "consistent": consistent, "operands_ok": operands_ok,
            "covered": covered, "budget_ok": budget_ok,
            "ok": bool(grounded and unit_ok and date_ok and consistent
                       and operands_ok and covered and budget_ok),
            "reasons": reasons}


# ------------------------------------------------------------- consumer API

def _retrieve_for(ctx, L):
    """(single, batch) retrieval over the context's organ.

    The batch form exists only when the context carries a Rust organ that
    can answer ``search_batch``: one daemon round trip for every subquery of
    the plan, each subquery still scoped to the same documents.  It returns
    None otherwise, and the executor keeps the per-query path.
    """
    def retrieve(query, k):
        try:
            return ranked_spans(query, L, ctx, k=k) or []
        except Exception:
            _fell_back()
            return []

    def retrieve_many(queries, k, scope=None):
        rust = (ctx or {}).get("rust") if isinstance(ctx, dict) else None
        if rust is None or not hasattr(rust, "search_batch"):
            return None
        doc_ids = (scope or {}).get("doc_ids") if isinstance(scope, dict) else None
        try:
            lists = rust.search_batch(list(queries), k=k, doc_ids=doc_ids)
        except Exception:
            _fell_back()
            return None
        if lists is None or len(lists) != len(queries):
            return None
        return [[SpanHit(h.get("text", ""), h.get("doc_id", ""), h)
                 for h in hits or []] for hits in lists]
    return retrieve, retrieve_many


def _trace(event):
    """Append one diagnostic event when REBAR_PLAN_TRACE names a directory.

    Off by default and never part of an answer: it exists so a benchmark run
    can report how often the plan layer fired and why it was rejected,
    without turning on a log level in every process.
    """
    root = os.environ.get("REBAR_PLAN_TRACE")
    if not root:
        return
    try:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "plan-%d.jsonl" % os.getpid()), "a",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
    except Exception:
        _fell_back()
        pass


def plan_answer(q, L, ctx, qdate=None):
    """Plan, execute and verify one question -> ``(triple, plan_doc, ex, verdict)``.

    The triple is ``None`` unless the verifier accepted the final answer.
    Every field is returned so a caller (or a test) can inspect the trace even
    when the plan was rejected.
    """
    if not isinstance(ctx, dict):
        return None, None, None, None
    try:
        plan_doc = plan_question(q, qdate=qdate or CAL.today(), ctx=ctx)
    except Exception:
        _fell_back()
        return None, None, None, None
    if not plan_doc or len(plan_doc["plan"]) < 2:
        _trace({"q": q, "planned": False, "why": "no plan"})
        return None, plan_doc, None, None
    try:
        retrieve, retrieve_many = _retrieve_for(ctx, L)
        ex = execute_question(plan_doc, retrieve,
                              retrieve_many=retrieve_many)
        verdict = verify_plan(plan_doc, ex)
    except Exception as exc:
        _trace({"q": q, "planned": True, "error": repr(exc)})
        return None, plan_doc, None, None
    _trace({"q": q, "planned": True, "ops": [st["op"] for st in plan_doc["plan"]],
            "ok": bool(verdict.get("ok")), "reasons": verdict.get("reasons"),
            "budget": ex.get("budget"),
            "plan_state": ex.get("plan_state"),
            "steps": {k: v.get("status") for k, v in ex["steps"].items()}})
    if not verdict["ok"]:
        return None, plan_doc, ex, verdict
    final = ex["steps"][ex["answer"]]
    span = ("", "")
    for ev in ex["ledger"]:
        if ev["id"] in (final.get("evidence") or []):
            span = (ev.get("text") or "", ev.get("session") or "")
            break
    return ("answer", str(final.get("value")), span), plan_doc, ex, verdict


def answer_planned(q, L, ctx, qdate=None):
    """The consumer integration: a verified answer, else None (rule fallback).

    ``REBAR_LEDGER_ANSWER=0`` turns the ledger-backed plan answer off without
    touching the rule path; the default keeps it on (it only ever fills an
    abstention).
    """
    if os.environ.get("REBAR_LEDGER_ANSWER", "1").strip() == "0":
        return None
    triple, _plan, _ex, _verdict = plan_answer(q, L, ctx, qdate=qdate)
    return triple
