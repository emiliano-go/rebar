"""Plan IR and rule-based planner for plan-execute-verify (PEV).

The episodic reader answers one question against one retrieval: it scores the
turns the question retrieved and extracts the best phrase.  That shape cannot
express a question whose answer is *computed* from several places - a span
between two events, a total over purchases, an ordering of two named things,
a count of every item mentioned across sessions - and when it tries, it
answers from whichever single turn scored highest.

This module is the planning half:

``plan_question``
    Reads the question's own grammar (comparison, interval, count, sum,
    difference, average, latest/earliest, list) and emits a small DAG of
    typed subgoals.  The IR is ``[{"id", "op", "args", "depends_on"}]``; a
    later arg may refer to an earlier step's value as ``"$<id>"``.

The executor and verifier that consume this IR live in
``consumer_plan_exec``.  Nothing here knows a dataset, a question id or a
gold answer.
"""
from core_py.loud import fell_back as _fell_back
import re

try:
    from . import consumer_calendar as CAL
    from .consumer_text import token_stem
    from .consumer_episodic import (_alternatives, _alt_clean, _stem_seq,
                                    _target_window)
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from consumer_text import token_stem
    from consumer_episodic import (_alternatives, _alt_clean, _stem_seq,
                                   _target_window)


# --------------------------------------------------------------------- IR

OPS = ("lookup", "filter_date", "count", "sum", "diff", "avg", "latest",
       "earliest", "order", "interval", "list")


def make_step(sid, op, args=None, depends_on=None):
    """One plan step.  ``args`` values may be ``"$<id>"`` references."""
    if op not in OPS:
        raise ValueError("unknown plan op %r" % (op,))
    return {"id": str(sid), "op": op, "args": dict(args or {}),
            "depends_on": [str(d) for d in (depends_on or [])]}


def validate_plan(plan):
    """Structural errors of a plan IR list (empty list means valid).

    Dependencies must name an EARLIER step: that is what makes the graph a
    DAG without a separate cycle check, and it keeps execution a fold.
    """
    errors = []
    if not isinstance(plan, list) or not plan:
        return ["plan is not a non-empty list"]
    seen = set()
    for i, st in enumerate(plan):
        where = "step %d" % i
        if not isinstance(st, dict):
            errors.append("%s: not an object" % where)
            continue
        sid = st.get("id")
        if not sid or not isinstance(sid, str):
            errors.append("%s: missing string id" % where)
            continue
        if sid in seen:
            errors.append("%s: duplicate id %r" % (where, sid))
        if st.get("op") not in OPS:
            errors.append("%s: unknown op %r" % (where, st.get("op")))
        if not isinstance(st.get("args", {}), dict):
            errors.append("%s: args is not an object" % where)
        deps = st.get("depends_on") or []
        if not isinstance(deps, list):
            errors.append("%s: depends_on is not a list" % where)
        else:
            for d in deps:
                if d not in seen:
                    errors.append("%s: dependency %r is not an earlier step"
                                  % (where, d))
        seen.add(sid)
    return errors


# ---------------------------------------------------------------- planner

_UNIT_RX = re.compile(
    r"\b(days?|weeks?|months?|years?|hours?|minutes?)\b", re.I)
_UNIT_CANON = {"day": "day", "week": "week", "month": "month",
               "year": "year", "hour": "hour", "minute": "minute"}
_MONEY_HINT = re.compile(
    r"\$|\b(?:spend|spent|pay|paid|cost|price|worth|dollars?|euros?|usd|eur)\b",
    re.I)
_AVG_RX = re.compile(r"\b(?:average|mean)\b", re.I)
_TOTAL_RX = re.compile(r"\b(?:total|altogether|combined|in all|overall)\b", re.I)
_LATEST_RX = re.compile(
    r"\b(?:latest|most recent|current|currently|now|newest|last time|"
    r"as of now|at the moment)\b", re.I)
_EARLIEST_RX = re.compile(r"\b(?:first|earliest|initially|oldest)\b", re.I)
_ORDER_RX = re.compile(
    r"\b(?:first|last|earlier|later|before|after|older|newer)\b", re.I)
_COUNT_RX = re.compile(r"\bhow many\b|\bnumber of\b|\bhow often\b", re.I)
_SUM_RX = re.compile(
    r"\bhow much\b.*\b(?:spend|spent|pay|paid|cost|total)\b|\bhow much\b|"
    r"\bwhat(?:'s| is) the total\b|\btotal (?:amount|cost|price|money)\b", re.I)
_DIFF_RX = re.compile(
    r"\bhow much (?:more|less)\b|\bdifference between\b|"
    r"\bhow (?:many|much) (?:more|fewer|less)\b|\bcompared (?:to|with)\b|"
    r"\bversus\b|\bvs\.?\b", re.I)
_INTERVAL_RX = re.compile(
    r"\bhow (?:many|much)\s+(?:days?|weeks?|months?|years?|hours?|minutes?)\b|"
    r"\bhow long\b|\bhow old\b|\bday(?:s)? between\b", re.I)
_AGO_RX = re.compile(r"\bago\b", re.I)
_SINCE_RX = re.compile(r"\bsince\b", re.I)
_LIST_RX = re.compile(
    r"\b(?:list|all of|everything|what are the|which are the|name all|"
    r"what did i (?:buy|get|own|have)|what (?:things|items))\b", re.I)


def _norm_q(q):
    return " ".join(str(q or "").split())


# A statement is not a question.  Teaching turns ("remember that my current
# cpu is several years old") reach the same consumer as questions, and a plan
# over one retrieves a whole operand set to answer nothing.  The interrogative
# words also cover questions written without a question mark.
_QUESTION_START = re.compile(
    r"^(?:what|which|who|whom|whose|when|where|why|how|did|do|does|have|has|"
    r"had|was|were|is|are|am|can|could|would|should|will|shall|may|might|"
    r"tell me|list|name|give me|show me|remind me|find|count|compare)\b", re.I)


def is_question(q):
    """Whether ``q`` asks something (ends with ``?`` or opens interrogatively)."""
    q = _norm_q(q)
    return q.endswith("?") or bool(_QUESTION_START.match(q))


def _unit_of(q):
    m = _UNIT_RX.search(q)
    if not m:
        return None
    return _UNIT_CANON.get(m.group(1).lower().rstrip("s"))


def _strip_operand(s):
    """An operand phrase without the question's scaffold around it."""
    s = _alt_clean(s)
    s = re.sub(r"^(?:when|the day|the time|that)\s+", "", s, flags=re.I)
    s = re.sub(r"\s*\b(?:happened|was it|did it)\b\s*$", "", s, flags=re.I)
    return s.strip(" ,.;:?!'\"")


def _between_operands(q):
    for rx in (r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*[?.!]?$",
               r"\bfrom\s+(.+?)\s+to\s+(.+?)\s*[?.!]?$"):
        m = re.search(rx, q, re.I)
        if m:
            a, b = _strip_operand(m.group(1)), _strip_operand(m.group(2))
            if a and b:
                return a, b
    return None


_ALT_BOUND = {"or", "and", "between", "than", "from", "to", "first", "last",
              "before", "after", "did", "do", "does", "have", "has", "had",
              "i", "happened", "was", "is", "the", "a", "an"}


def _expand_alt(q, alt):
    """The full noun phrase the alternative is the tail of.

    ``_alternatives`` returns the capitalised run it recognised, which can be
    only the last words of a longer name ("American Southwest" for "the family
    road trip across the American Southwest").  An ordering answer must be the
    thing the question named, so the phrase is grown left up to a clause
    boundary; articles are harmless because grading normalises them.
    """
    toks = list(re.finditer(r"[A-Za-z0-9'\u2019&.-]+", q))
    m = re.search(re.escape(alt), q, re.I)
    if not m:
        return alt
    idx = [i for i, t in enumerate(toks)
           if t.start() >= m.start() and t.end() <= m.end()]
    if not idx:
        return alt
    a, b = idx[0], idx[-1]
    while a > 0 and b - a < 8:
        w = toks[a - 1].group(0).lower()
        if w in _ALT_BOUND and w != "the":
            break
        a -= 1
    out = q[toks[a].start():toks[b].end()].strip()
    return re.sub(r"^the\s+", "", out, flags=re.I)


def _after_did_i(q):
    m = re.search(r"\b(?:did|have|has|do)\s+i\s+(.+?)\s*[?.!]?$", q, re.I)
    return _strip_operand(m.group(1)) if m else None


def _since_operand(q):
    m = re.search(r"\bsince\s+(?:i\s+)?(.+?)\s*[?.!]?$", q, re.I)
    return _strip_operand(m.group(1)) if m else None


def _action_word(q):
    m = re.search(r"\b(?:did|have|has|do)\s+i\s+([a-z]+)", q, re.I)
    return m.group(1).lower() if m else ""


def _operand_query(operand, q):
    """A focused retrieval query for one operand: the operand, plus the verb
    the question asks about, so "the bike" in a *buy* question does not read
    a bike-maintenance session."""
    act = _action_word(q)
    if act and token_stem(act) in set(_stem_seq(operand)):
        act = ""
    return " ".join(x for x in (operand, act) if x)


def _more_than_operands(q):
    m = re.search(
        r"\bmore\s+(?:did|have|do)?\s*(?:i\s+)?(?:\w+)\s+(?:on|for|in|at)\s+"
        r"(.+?)\s+than\s+(?:on|for|in|at)?\s*(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return _strip_operand(m.group(1)), _strip_operand(m.group(2))
    m = re.search(
        r"\bmore\s+(?:did|have|do)?\s*(?:i\s+)?(?:\w+)\s+(?:on|for|in|at)\s+"
        r"(.+?)\s+(?:compared (?:to|with)|versus|vs\.?)\s+(.+?)\s*[?.!]?$",
        q, re.I)
    if m:
        return _strip_operand(m.group(1)), _strip_operand(m.group(2))
    m = re.search(r"\bdifference between\s+(.+?)\s+and\s+(.+?)\s*[?.!]?$",
                  q, re.I)
    if m:
        return _strip_operand(m.group(1)), _strip_operand(m.group(2))
    return None


def _topic(q):
    """The subject the question asks about, for a plain lookup goal."""
    s = re.sub(r"^\s*(?:what|which|who|when|where|how many|how much|how long|"
               r"did|do|does|have|has|had|was|were|is|are|can|could)\b\s*",
               "", q, flags=re.I)
    s = re.sub(r"^\s*(?:(?:is|are|was|were|do|does|did|have|has|had|can|"
               r"could|would|should)\b\s*)+", "", s, flags=re.I)
    s = re.sub(r"^\s*(?:you|i)\s+", "", s, flags=re.I)
    s = re.sub(r"^\s*(?:please|tell me|remind me|let me know)\b\s*", "",
               s, flags=re.I)
    s = re.sub(r"\b(?:did|do|does|have|has|had)\s+i\b", " ", s, flags=re.I)
    return _strip_operand(s) or _strip_operand(q)


def _window(q, qdate):
    """The date window the question itself names, or None."""
    if not qdate:
        return None
    try:
        w = _target_window(q, qdate)
    except Exception:
        _fell_back()
        return None
    if not w:
        return None
    lo, hi = w[0], w[1]
    return (CAL._t(lo).isoformat(), CAL._t(hi).isoformat())


def _frame(q, qdate):
    alts = [a for a in (_expand_alt(q, _alt_clean(x))
                        for x in _alternatives(q)) if a]
    unit = _unit_of(q)
    frame = {"intent": "lookup", "unit": unit, "operands": [],
             "answer_kind": "span", "window": _window(q, qdate),
             "alternatives": alts[:4]}
    between = _between_operands(q)
    dur_ask = bool(unit or re.search(r"\bhow long\b|\bhow old\b", q, re.I))
    if dur_ask and (between or _INTERVAL_RX.search(q) or _AGO_RX.search(q)
                    or _SINCE_RX.search(q)):
        if between:
            frame.update(intent="interval", mode="between",
                         operands=list(between), answer_kind="duration")
        elif _AGO_RX.search(q):
            ev = _after_did_i(q) or _since_operand(q) or _topic(q)
            frame.update(intent="interval", mode="ago", operands=[ev],
                         answer_kind="duration")
        elif _SINCE_RX.search(q):
            ev = _since_operand(q) or _after_did_i(q) or _topic(q)
            frame.update(intent="interval", mode="since", operands=[ev],
                         answer_kind="duration")
        else:
            ev = _after_did_i(q) or _topic(q)
            frame.update(intent="interval", mode="take", operands=[ev],
                         answer_kind="duration")
        return frame
    if _ORDER_RX.search(q) and len(alts) >= 2 and re.search(
            r"\bwhich\b|\bwhat\b|\bwho\b|\bfirst\b|\blast\b|\bmore recent\b",
            q, re.I):
        frame.update(intent="order", operands=alts[:2], answer_kind="entity",
                     prefer=("last" if re.search(
                         r"\b(?:last|later|after|newer|most recent)\b", q, re.I)
                         else "first"))
        return frame
    if _DIFF_RX.search(q):
        got = _more_than_operands(q)
        if got:
            frame.update(intent="diff", operands=list(got),
                         answer_kind="number")
            return frame
    if _AVG_RX.search(q):
        frame.update(intent="avg", operands=[_topic(q)], answer_kind="number")
        return frame
    if _COUNT_RX.search(q):
        frame.update(intent="count", operands=[_topic(q)], answer_kind="count")
        return frame
    if _SUM_RX.search(q) and _MONEY_HINT.search(q):
        frame.update(intent="sum", operands=[_topic(q)], answer_kind="money")
        return frame
    if _LATEST_RX.search(q):
        prev = re.search(r"\b(?:previous|prior|before (?:the|my) current|"
                         r"used to|previously)\b", q, re.I)
        frame.update(intent="latest", operands=[_topic(q)],
                     answer_kind="span", latest_index=2 if prev else 1)
        return frame
    if _EARLIEST_RX.search(q) and re.search(r"\bwhen\b|\bwhat\b|\bwhich\b",
                                            q, re.I):
        asks_when = bool(re.search(r"\bwhen\b|\bwhat date\b|\bwhat day\b|"
                                   r"\bwhich date\b|\bhow long\b", q, re.I))
        frame.update(intent="earliest", operands=[_topic(q)],
                     answer_kind="date" if asks_when else "span")
        return frame
    if _LIST_RX.search(q):
        frame.update(intent="list", operands=[_topic(q)], answer_kind="list")
        return frame
    frame["operands"] = [_topic(q)]
    return frame


def _lookup(sid, query, want, deps=None, cardinality="all", extra=None):
    args = {"query": query, "want": want, "cardinality": cardinality}
    if extra:
        args.update(extra)
    return make_step(sid, "lookup", args, deps)


def _plan_for(frame):
    """The step list for a frame, or None when the shape is not plannable."""
    it = frame["intent"]
    ops = frame.get("operands") or []
    if it == "interval":
        mode = frame["mode"]
        if mode == "between":
            a, b = ops[0], ops[1]
            return [ _lookup("g1", _operand_query(a, frame["question"]), "date",
                              extra={"role": "a", "operand": a}),
                     _lookup("g2", _operand_query(b, frame["question"]), "date",
                              extra={"role": "b", "operand": b}),
                     make_step("g3", "interval",
                               {"a": "$g1", "b": "$g2",
                                "unit": frame.get("unit") or "day",
                                "mode": "between"}, ["g1", "g2"])]
        ev = ops[0]
        return [_lookup("g1", _operand_query(ev, frame["question"]), "date"),
                make_step("g2", "interval",
                          {"a": "$g1", "b": "$qdate",
                           "unit": frame.get("unit") or "day",
                           "mode": frame["mode"]}, ["g1"])]
    if it == "order":
        a, b = ops[0], ops[1]
        return [_lookup("g1", _operand_query(a, frame["question"]), "date",
                        extra={"role": "a", "operand": a}),
                _lookup("g2", _operand_query(b, frame["question"]), "date",
                        extra={"role": "b", "operand": b}),
                make_step("g3", "order",
                          {"a": "$g1", "b": "$g2",
                           "prefer": frame.get("prefer", "first"),
                           "a_label": a, "b_label": b}, ["g1", "g2"])]
    if it == "diff":
        a, b = ops[0], ops[1]
        return [_lookup("g1", a, "money", extra={"role": "a", "operand": a}),
                _lookup("g2", b, "money", extra={"role": "b", "operand": b}),
                make_step("g3", "sum", {"in": "$g1"}, ["g1"]),
                make_step("g4", "sum", {"in": "$g2"}, ["g2"]),
                make_step("g5", "diff", {"a": "$g3", "b": "$g4"},
                          ["g3", "g4"])]
    if it == "count":
        return [_lookup("g1", ops[0], "list"),
                make_step("g2", "count", {"in": "$g1"}, ["g1"])]
    if it == "sum":
        return [_lookup("g1", ops[0], "money"),
                make_step("g2", "sum", {"in": "$g1"}, ["g1"])]
    if it == "avg":
        return [_lookup("g1", ops[0], "number"),
                make_step("g2", "avg", {"in": "$g1"}, ["g1"])]
    if it == "latest":
        return [_lookup("g1", ops[0], "any"),
                make_step("g2", "latest", {"in": "$g1"}, ["g1"])]
    if it == "earliest":
        return [_lookup("g1", ops[0],
                        "date" if frame.get("answer_kind") == "date" else "list"),
                make_step("g2", "earliest", {"in": "$g1"}, ["g1"])]
    if it == "list":
        return [_lookup("g1", ops[0], "list"),
                make_step("g2", "list", {"in": "$g1"}, ["g1"])]
    return None


def plan_question(q, qdate=None, ctx=None):
    """Question -> ``{"question", "qdate", "frame", "plan", "answer"}`` or None.

    ``qdate`` is the day the question is asked (the archive's base date); a
    relative expression in the question resolves against it, never against
    the wall clock of the machine.
    """
    q = _norm_q(q)
    if len(q) < 4 or not is_question(q):
        return None
    qdate = qdate or CAL.today()
    frame = _frame(q, qdate)
    frame["question"] = q
    plan = _plan_for(frame)
    if not plan:
        return None
    errors = validate_plan(plan)
    if errors:
        return None
    return {"question": q, "qdate": qdate, "frame": frame, "plan": plan,
            "answer": plan[-1]["id"]}

