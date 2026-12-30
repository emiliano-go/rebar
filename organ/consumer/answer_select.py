"""Answer selection over the evidence a turn already retrieved.

Retrieval and reading are two decisions, and the reader is a first-plausible
-phrase decision: the highest-ranked sentence that yields any answer-shaped
phrase owns the turn.  Once coverage-first keeps every retrieved session in
the working set, that habit is the remaining loss - the evidence is present,
but one sentence is read and the rest of the archive is not consulted.

This module turns the answer into a selection over candidates instead of a
first hit.  A candidate is a value proposed by one mechanism, tagged with
where it came from and what kind of value it is:

``primary``    the answer the ordinary routing already produced;
``ledger``     one of the structured sidecar's typed arms (count, sum,
               state, order, interval) over the whole archive;
``aggregate``  one arithmetic pass over the whole archive (total, count,
               difference, average, earliest/latest);
``synthesis``  a typed plan (day difference, order) replayed over rows;
``state``      the latest dated value the structured ledger states;
``rust``       the Rust event index's own aggregate hint.

The default is ``off``.  ``REBAR_ANSWER_ARB=shadow`` collects and records
every candidate and changes nothing.  ``on`` additionally applies
:func:`choose`, a conservative policy that only replaces an answer that is
not answer-shaped or whose evidence is older than a typed state.  ``off``
is the old line exactly - no extra work, no trace.

The module never looks an answer up and never reads the gold: candidates
come from mechanisms that already exist over the turn's own evidence, and
the trace is an offline join with the benchmark.
"""
from core_py.loud import fell_back as _fell_back
import re

MODES = ("off", "shadow", "on")

#: Kinds a strict wh-question can ask for, and the shape words that mark it.
_KIND_RX = (
    ("date", re.compile(r"^\s*when\b|\bwhat (?:date|day|month|year)\b|"
                        r"\bwhich (?:date|day|month|year)\b|\bhow long ago\b",
                        re.I)),
    ("duration", re.compile(r"\bhow long\b|\bhow (?:many|much) "
                            r"(?:days?|weeks?|months?|years?|hours?|minutes?)"
                            r"\b|\bhow old\b", re.I)),
    ("money", re.compile(r"\bhow much\b.*\b(?:pay|paid|spend|spent|cost|"
                         r"worth|raise|raised|earn|earned|save|saved)\b|"
                         r"\bhow much (?:money|did)\b|\bprice of\b", re.I)),
    ("frequency", re.compile(r"\bhow often\b|\bhow frequently\b", re.I)),
    ("count", re.compile(r"\bhow many\b|\bnumber of\b", re.I)),
    ("place", re.compile(r"^\s*where\b|\bwhat (?:city|country|state|"
                        r"province|region|town|county|place)\b", re.I)),
    ("person", re.compile(r"^\s*who\b|\bwhom\b|\bwhose\b", re.I)),
    ("name", re.compile(r"\b(?:last|first|full|middle|nick)\s+name\b|"
                        r"\b(?:name|title)\b|"
                        r"\bwhat\s+(?:play|song|book|"
                        r"movie|film|show|series|restaurant|hotel|store|"
                        r"shop|game|podcast|album|novel)\b|"
                        r"\b(?:brand|company)\b|\bwhich\s+"
                        r"(?:play|song|book|movie|film|show|series|"
                        r"restaurant|hotel|store|shop|game|podcast|album)\b",
                        re.I)),
    # "Can you remind me of the name..." is a request, not a yes/no question:
    # the specific asked kind (name/place/person) is tested before boolean.
    ("boolean", re.compile(r"^\s*(?:is|are|was|were|do|does|did|have|has|"
                           r"had|will|would|should|can|could)\b", re.I)),
)

_META = re.compile(
    r"^(?:here'?s|let me|would you|feel free|i can|i'?ll|i'?m|i'?ve|"
    r"is there anything|hope (?:this|that)|sure\b|of course|certainly|"
    r"great\b|okay\b|hmm\b|anyway\b|using\b|it'?s\b|that'?s\b|"
    r"you'?re\b|we'?re\b|they'?re\b|there'?s\b|wow\b|hey\b|"
    r"since\b|because\b|although\b|though\b|"
    r"what(?:'s|\s+is|\s+was|\s+are|\s+were)\b)", re.I)
#: A leading spoken discourse marker ("yeah, the GPS"): the phrase after it
#: may be the answer's subject, but the marker itself makes the value a
#: fragment of the speaker's turn, not an answer.  "yes"/"no" alone are kept
#: as boolean answers; only the comma/colon parenthetical form is a fragment.
_DISCOURSE = re.compile(
    r"^(?:yeah|yes|no|well|oh|so|actually|basically|honestly|anyway|okay|"
    r"ok|hmm|uh|um|right)\b\s*[,;:]", re.I)
_QUESTION = re.compile(
    r"(?:\?\s*$|^\s*(?:what|which|who|whom|whose|when|where|why|how|is|are|"
    r"was|were|do|does|did|have|has|had|can|could|would|should|will)\b)", re.I)
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")
_NUM_WORD = re.compile(
    r"^(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
    r"thousand|million|dozen|couple)$", re.I)
_CHOICE_Q = re.compile(
    r"\bor\b|\bbetween\b|\bvs\.?\b|\bwhich\b.*\b(?:first|last)\b|"
    r"\bwhat\b.*\b(?:first|last)\b", re.I)
_FREQ = re.compile(
    r"\b(?:every|each)\s+(?:single\s+)?(?:day|morning|evening|night|week|"
    r"weekend|month|year|other\s+\w+)\b|"
    r"\b(?:once|twice|three\s+times|four\s+times|five\s+times|"
    r"\d+\s+times)\s+(?:a|per|each)\s+(?:day|week|month|year)\b|"
    r"\b(?:daily|weekly|monthly|yearly|annually)\b", re.I)
_MONTH = re.compile(
    r"^(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\.?$", re.I)
_WEEKDAY = re.compile(
    r"^(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\.?$",
    re.I)
_STATE_Q = re.compile(
    r"\b(?:now|currently|current|latest|most recent|still|changed|update|"
    r"updated|nowadays|at the moment|these days|highest|lowest)\b", re.I)
_AGG_Q = re.compile(
    r"\b(?:total|altogether|combined|average|mean|most|least|fewest|"
    r"best|worst|difference|spend|spent|cost|paid)\b", re.I)
_ORDER_Q = re.compile(r"\b(?:first|earliest|latest|older|newer)\b", re.I)
_DUR_DIFF_Q = re.compile(
    r"\bhow (?:long|many (?:days?|weeks?|months?|years?|hours?|minutes?))\b"
    r".*\b(?:before|after|since|ago)\b", re.I)
_DATE = re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|"
                   r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
                   r"[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?\b", re.I)
_DUR = re.compile(r"\b(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|"
                  r"seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
                  r"forty|fifty|hundred)\s*(?:second|minute|hour|day|week|"
                  r"month|year)s?\b", re.I)
_FREQ = re.compile(
    r"(?:every|each)\s+(?:single\s+)?(?:day|morning|evening|night|week|"
    r"weekend|month|year|other\s+\w+)|\b(?:once|twice|"
    r"(?:three|four|five|six|seven|eight|nine|ten|\d+)\s+times?)\s+"
    r"(?:a|per|each)\s+(?:day|week|month|year)|"
    r"\b(?:daily|weekly|monthly|yearly|annually)\b", re.I)
_MONEY = re.compile(r"[$€£¥]\s?\d|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars?|euros?|"
                    r"bucks)\b", re.I)


def mode():
    import os
    raw = str(os.environ.get("REBAR_ANSWER_ARB") or "on").strip().lower()
    return raw if raw in MODES else "on"


def enabled():
    return mode() != "off"


def asked_kind(q):
    """The kind of value the question asks for, or '' when it is open."""
    for name, rx in _KIND_RX:
        if rx.search(str(q or "")):
            return name
    return ""


def is_question(q):
    """Whether ``q`` asks something, so a stage runs on questions only.

    Ingestion's fact-teaching calls ("remember that ...") travel the same
    consumer entry point as a question; they are not turns to select an
    answer for, and paying for candidate generation on each of them would
    make the diagnostic cost scale with the archive, not with the questions.
    """
    return bool(_QUESTION.search(str(q or "")))


#: How well a candidate's surface kind answers each asked kind.  A strict
#: asked type is a constraint, not a preference: a date question answered
#: with a person is wrong even when the person is topical.
_KIND_MATCH = {
    "date": {"date": 3.0, "number": 0.5, "entity": 0.2},
    "duration": {"duration": 3.0, "number": 0.8, "entity": 0.2},
    "money": {"money": 3.0, "number": 0.8, "entity": 0.2},
    "frequency": {"frequency": 3.0, "entity": 2.0, "number": 0.5,
                  "passage": -0.5},
    "count": {"number": 3.0, "frequency": 1.5, "entity": 0.4},
    "boolean": {"boolean": 3.0, "entity": 0.3},
    "place": {"entity": 1.5, "passage": -0.5},
    "person": {"entity": 1.5, "passage": -0.5},
    "name": {"entity": 3.0, "passage": -0.5},
}


def type_score(q, candidate):
    """How well one candidate's kind answers the kind the question asks."""
    want = asked_kind(q)
    if not want or want == "entity":
        return 0.0
    return _KIND_MATCH.get(want, {}).get(candidate.kind, 0.0)


def shape_ok(q, value):
    """Whether ``value`` has a surface kind the question can be answered by.

    This is the answer-shape half of the type contract: the asked kind is a
    constraint, so a value whose kind is not in the asked kind's match table
    (a price for a "where", an entity for a "how many") is not an answer even
    if the sentence around it is topical.  An open question accepts anything.
    """
    want = asked_kind(q)
    if not want:
        return True
    return _KIND_MATCH.get(want, {}).get(kind_of(value), 0.0) >= 0.5


def refine(q, value):
    """Trim a candidate to its answer boundary, respecting the asked type.

    Extraction is good at finding the phrase and careless about where it
    stops.  The boundary is a property of the asked type: a count ends at
    its number, a date at its date, a place at the end of the name, and a
    passage is cut back to the clause that carries the question's words.
    """
    s = _clean(value, 300)
    if not s:
        return s
    want = asked_kind(q)
    kind = kind_of(s)
    if want == "date":
        m = _DATE.search(s)
        if m and m.group(0).strip() != s:
            return m.group(0).strip()
    if want == "money":
        m = _MONEY.search(s)
        if m and m.group(0).strip() != s:
            return m.group(0).strip()
    if want == "duration":
        m = _DUR.search(s)
        if m and m.group(0).strip() != s:
            return m.group(0).strip()
    if want == "count" and kind not in ("number", "boolean"):
        m = _NUM.search(s)
        if m and m.group(0).strip() != s:
            return m.group(0).strip()
    # a leading possessive is never part of the answer
    s = re.sub(r"^(?:its|their)\s+", "", s, flags=re.I)
    # a passage keeps its first clause: the rest is explanation
    if len(s.split()) > 12:
        s = re.split(r"\s*[;]\s*|\s+(?:which|that|who|whom|where|when|"
                     r"because|while|although)\s+", s, maxsplit=1)[0]
    return s.strip(" ,;:")


def arbitrate(q, candidates):
    """The best candidate by asked type, then source trust, then length.

    Deterministic and total: ties fall back to the candidate order (primary
    first), so the function never invents a preference between equals.
    """
    if not candidates:
        return None
    source_rank = {"primary": 2.0, "state": 1.6, "synthesis": 1.4,
                   "aggregate": 1.2, "ledger": 1.0, "rust": 0.8}

    def key(pair):
        i, c = pair
        return (type_score(q, c) + source_rank.get(c.source, 0.0),
                -len(c.value.split()), -i)

    return max(enumerate(candidates), key=key)[1]


def kind_of(value):
    """The surface kind of one candidate value."""
    s = str(value or "").strip()
    if not s:
        return "empty"
    if _MONEY.search(s):
        return "money"
    if _DATE.search(s) or _MONTH.fullmatch(s) or _WEEKDAY.fullmatch(s):
        return "date"
    if _DUR.search(s):
        return "duration"
    if _FREQ.fullmatch(s.strip(" .,;:!?")):
        return "frequency"
    if _NUM.fullmatch(s.replace(",", "")) or _NUM_WORD.fullmatch(s):
        return "number"
    if re.match(r"^(?:yes|no)\b", s, re.I) and len(s.split()) <= 5:
        return "boolean"
    if len(s.split()) > 12:
        return "passage"
    return "entity"


def _clean(value, limit=200):
    s = " ".join(str(value or "").split())
    return s[:limit]


def _tokens(value):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'&-]*", str(value or "").lower())
            if len(w) >= 2]


def echo(q, value):
    """Whether the whole answer merely repeats the question's own words.

    "What was the rotation for Admon?" answered with "Admon" is an echo of
    the question, not the thing asked for; the same for any short non-typed
    phrase made only of question tokens.  Numbers, dates and booleans are
    exempt because a typed value can be quoted in the question ("How many
    of the 5 people...", "Did the 3rd train leave?").
    """
    kind = kind_of(value)
    if kind in ("number", "boolean", "date", "money", "duration"):
        return False
    # A choice question names its options, so repeating one is the answer
    # ("Which did I do first, the bike or the car?" -> "bike"), not an echo.
    if _CHOICE_Q.search(str(q or "")):
        return False
    toks = _tokens(value)
    if not toks or len(toks) > 4:
        return False
    return all(t in set(_tokens(q)) for t in toks)


def _descriptive_name(value):
    """A lowercase descriptive phrase where a name/title was asked for."""
    words = [w for w in re.split(r"\s+", str(value or "").strip()) if w]
    if not words or any(w[0].isupper() for w in words):
        return False
    return "-" in str(value) or len(words) >= 4


def weak(value, q):
    """Whether a candidate is not answer-shaped enough to own the turn.

    Three general shapes: empty, a passage where a short value was asked, and
    a value that is only question/meta furniture.  A list question is exempt
    from the passage rule - its answer is a list.
    """
    s = str(value or "").strip()
    if not s:
        return True
    if _META.match(s):
        return True
    if s.endswith("?"):
        return True
    if echo(q, s):
        return True
    kind, want = kind_of(s), asked_kind(q)
    if _DISCOURSE.match(s) and want != "boolean":
        return True
    if want == "name" and _descriptive_name(s):
        return True
    if kind == "passage" and want not in ("", "entity"):
        return True
    if want and want not in ("", "entity"):
        # The asked kind is a constraint: allow only surface kinds that can
        # answer it (from the same contract type_score uses), so an entity
        # cannot answer a count and a money fragment cannot answer a place.
        if _KIND_MATCH.get(want, {}).get(kind, 0.0) < 0.5:
            return True
    return False


class Candidate:
    """One mechanism's proposed value, with the provenance the trace keeps."""

    __slots__ = ("source", "value", "kind", "detail")

    def __init__(self, source, value, detail=None):
        self.source = str(source)
        self.value = str(value or "")
        self.kind = kind_of(self.value)
        self.detail = detail or {}

    def as_dict(self):
        out = {"source": self.source, "value": _clean(self.value),
               "kind": self.kind}
        for key, val in self.detail.items():
            if isinstance(val, (str, int, float, bool)) or val is None:
                out[key] = val
            elif isinstance(val, (list, tuple)):
                out[key] = [_clean(x, 80) for x in val[:6]]
            elif isinstance(val, dict):
                out[key] = {k: _clean(v, 80) for k, v in list(val.items())[:6]}
        return out


def _ledger_candidate(q, ctx):
    try:
        from . import episodic_ledger as EP
    except ImportError:
        import episodic_ledger as EP
    led = (ctx or {}).get("ledger") if isinstance(ctx, dict) else None
    if not led:
        return None
    try:
        value = EP.ledger_answer(q, led)
    except Exception:
        _fell_back()
        return None
    return Candidate("ledger", value) if value else None


def _aggregate_candidate(q, ctx, turns):
    try:
        from . import consumer_aggregate as AGG
    except ImportError:
        import consumer_aggregate as AGG
    if not AGG.aggregate_intent(q):
        return None
    evidence = AGG.archive_spans(ctx) or turns
    if not evidence:
        return None
    meta = {}
    try:
        value = AGG.aggregate_answer(q, evidence, meta=meta)
    except Exception:
        _fell_back()
        return None
    if not value:
        return None
    return Candidate("aggregate", value, {
        "op": meta.get("op"), "unit": meta.get("unit"),
        "complete": meta.get("complete")})


def _synthesis_candidate(q, ctx, turns):
    try:
        from . import synthesis
    except ImportError:
        import synthesis
    if not turns:
        return None
    try:
        out = synthesis.attempt(q, ctx, turns=turns, stage="shadow")
    except Exception:
        _fell_back()
        return None
    if out is None:
        return None
    return Candidate("synthesis", out.value, {
        "op": out.op, "derived": bool(out.derived),
        "operands": list(out.operands), "support": len(out.support or ())})


def _rust_candidate(q, ctx):
    """The Rust event index's own aggregate hint (count/sum/diff/interval).

    The event index holds every dated statement with its supersession, so it
    can compute what one retrieved span cannot; the hint is a candidate like
    any other and never bypasses selection. An older binary without the
    ``events`` op returns None and nothing changes.
    """
    rust = (ctx or {}).get("rust") if isinstance(ctx, dict) else None
    if rust is None or not hasattr(rust, "events"):
        return None
    try:
        rep = rust.events("aggregate", q)
    except Exception:
        _fell_back()
        return None
    hint = (rep or {}).get("answer") if isinstance(rep, dict) else None
    if not isinstance(hint, dict) or not hint.get("value"):
        return None
    return Candidate("rust", hint.get("value"), {
        "op": hint.get("kind"), "unit": hint.get("unit"),
        "confidence": hint.get("confidence")})


def _state_candidate(q, ctx):
    """The latest dated value the ledger states for this question."""
    try:
        from . import state_resolve as SR
    except ImportError:
        import state_resolve as SR
    led = (ctx or {}).get("ledger") if isinstance(ctx, dict) else None
    if not led:
        return None
    try:
        row = SR.best_state(q, led)
    except Exception:
        _fell_back()
        return None
    if not row or not row.get("value"):
        return None
    return Candidate("state", row["value"], {
        "date": row.get("date"),
        "score": round(float(row.get("score") or 0), 3),
        "kind": row.get("kind"),
        "intent": row.get("intent"),
        "cued": row.get("cued")})


def collect(q, ctx, turns, primary=None, primary_detail=None):
    """Every candidate this turn's evidence can propose, primary first."""
    out = []
    if primary:
        out.append(Candidate("primary", primary, primary_detail))
    for make in (lambda: _ledger_candidate(q, ctx),
                 lambda: _aggregate_candidate(q, ctx, turns),
                 lambda: _synthesis_candidate(q, ctx, turns),
                 lambda: _state_candidate(q, ctx),
                 lambda: _rust_candidate(q, ctx)):
        try:
            got = make()
        except Exception:
            _fell_back()
            got = None
        if got is not None and got.value:
            out.append(got)
    return out


def _reaches(said, floor: float) -> bool:
    """Whether a stated figure is at least `floor`. None states nothing and is the caller's own word;
    anything that is no number is no evidence."""
    if said is None:
        return True
    try:
        return float(said) >= floor         # not-a-number reaches nothing
    except (TypeError, ValueError, OverflowError):
        return False


def reliable(candidate):
    """Whether a candidate carries its own evidence of being a value.

    A weak primary is only replaced by a candidate whose mechanism reports
    the result as complete/derived/typed/confident; a low-confidence hint
    (the Rust count at 0.5, a state mention scored 0.2) is a prompt for the
    reader, not proof that overrules a read span.  A missing detail is the
    caller's assertion of a typed candidate (the unit tests build those
    directly) and is trusted.
    """
    detail = candidate.detail or {}
    if candidate.source == "state":
        return _reaches(detail.get("score"), 2.0)
    if candidate.source == "rust":
        return _reaches(detail.get("confidence"), 0.8)
    if candidate.source == "synthesis":
        return bool(detail.get("derived"))
    if candidate.source == "aggregate":
        return detail.get("complete") is not False
    return True


def choose(q, candidates):
    """The candidate the turn should answer with (None: keep the primary).

    Conservative on purpose, and only the cases where the reader is not a
    reader:

    * a state candidate stated LATER than the primary's own evidence
      replaces it when the primary is empty or the state has a typed tie
      (the asked unit or counted noun follows it): a restated count is a
      new state, but a bare later number is not evidence enough to overrule
      a non-empty answer;
    * a weak primary (empty, meta furniture, a passage when a short value
      was asked) is replaced by the highest-priority strong candidate;
    * a derived candidate (a typed plan that replayed arithmetic over rows)
      replaces a primary number that it disagrees with, because one
      sentence is not a computation;
    * otherwise the primary stays.
    """
    if not candidates:
        return None
    primary = candidates[0]
    rest = [c for c in candidates[1:] if c.value and not weak(c.value, q)]
    primary_date = str(primary.detail.get("date") or "")
    # A state mention is a value at one point in time, not a computation.
    # Questions that ask for a set operation (total, most, first) or a
    # duration difference are answered by their own mechanisms; letting a
    # single mention of the latest item replace that answer loses cases.
    state_question = bool(_STATE_Q.search(q))
    state_shape = not (_CHOICE_Q.search(q) or _AGG_Q.search(q)
                       or _ORDER_Q.search(q) or _DUR_DIFF_Q.search(q))
    want = asked_kind(q)
    for cand in rest:
        if cand.source != "state":
            continue
        # A later state is only an update of the SAME asked kind: a more
        # specific value ("nine months" for "how long") is not superseded
        # by a less answer-shaped one ("nine") just because it is later.
        if (not shape_ok(q, cand.value)
                or type_score(q, cand) < type_score(q, primary)):
            continue
        typed = _reaches(cand.detail.get("score") or 0, 2.0)
        if not typed:
            continue
        # Without an explicit state cue, only a short value of the exact
        # asked surface kind may replace a read answer; a state mention of
        # another shape is a prompt for the reader, not an update.
        exact_kind = bool(want) and type_score(q, cand) >= 3.0 \
            and len(str(cand.value).split()) <= 4
        if not state_shape:
            continue
        if not (state_question or exact_kind):
            continue
        date = str(cand.detail.get("date") or "")
        intent = str(cand.detail.get("intent") or "current")
        if intent in ("previous", "initial"):
            have = primary.value.strip().lower()
            if not have or cand.value.strip().lower() != have:
                return cand
            continue
        if not primary_date and date:
            # The primary span did not carry a date but the state statement
            # does: its day is the later evidence.
            return cand
        if primary_date and date > primary_date:
            return cand
        # Same-day update: the resolver ordered statements by message order
        # and found an explicit update cue (now/currently/changed/back to/
        # again), or the value has the exact asked surface, so the later
        # statement is the current value even though the session date did
        # not advance.
        elif (primary_date and date == primary_date
              and (cand.detail.get("cued") or exact_kind)
              and cand.value.strip().lower() != primary.value.strip().lower()):
            return cand
    if weak(primary.value, q):
        strong = []
        for c in rest:
            if not reliable(c):
                continue
            # One mention of a state only fills a weak answer when it has
            # the exact asked surface and the question is not a set/order
            # computation; a loose state value would displace the reader's
            # own later repair.
            if c.source == "state":
                score = type_score(q, c)
                if not state_shape:
                    continue
                if not (state_question or score >= 3.0
                        or (score >= 1.5
                            and str(c.value)[:1].isupper())):
                    continue
            strong.append(c)
        if not strong:
            return None
        best = arbitrate(q, strong)
        return best if best is not None else strong[0]
    for cand in rest:
        if cand.source == "synthesis" and cand.detail.get("derived"):
            if kind_of(primary.value) == "number" or kind_of(cand.value) == "number":
                return cand
    # Type-aware arbitration: when the primary is answer-shaped but of the
    # wrong kind and another mechanism proposes the asked kind, the typed
    # candidate wins.  The margin keeps a same-kind alternative from
    # displacing a primary on a tie.
    best = arbitrate(q, rest)
    if best is not None and type_score(q, best) > type_score(q, primary) + 0.5:
        return best
    return None


# ------------------------------------------------------- no-answer gate

#: Gate modes for the extractive answer.  ``off`` is the pre-gate line,
#: ``shadow`` records the confidence without acting, and the two calibrated
#: modes answer only above a confidence fitted on a SQuAD dev split that is
#: paragraph-disjoint from the reported 1k slice (no SQuAD train split is
#: available locally).  Do not fit these on a reported slice.
GATE_MODES = ("off", "shadow", "balanced", "calibrated", "strict")

try:
    from ..policy_config import value as _policy_value
except ImportError:  # flat import path (script/test)
    from policy_config import value as _policy_value

#: confidence = support * min(1, sentence score / SCORE_REF).
#: Values are versioned in configs/runtime_policy.json (provenance: SQuAD2
#: dev split).  Neutral fallbacks keep the gate closed if config is absent.
SCORE_REF = float(_policy_value("answer_select", "score_ref", 1.0))
GATE_THRESHOLDS = {
    str(k): float(v)
    for k, v in (_policy_value("answer_select", "thresholds", {}) or {}).items()
}


def gate_mode():
    import os
    default = str(
        _policy_value("answer_select", "mode_default", "shadow")).strip().lower()
    raw = str(os.environ.get("REBAR_QA_GATE") or default).strip().lower()
    if raw not in GATE_MODES:
        return "shadow"
    if raw in ("balanced", "calibrated", "strict") and raw not in GATE_THRESHOLDS:
        return "shadow"
    return raw


_NEG_Q = re.compile(r"\b(?:not|never|without|no)\b|n't\b", re.I)


def answer_confidence(support, top_score):
    """Calibrated confidence of one extractive answer."""
    return round(float(support or 0.0)
                 * min(1.0, max(0.0, float(top_score or 0.0)) / SCORE_REF), 4)


def gate(q, value, support=0.0, top_score=0.0, mode=None):
    """(allow, confidence, threshold) for one chosen answer.

    ``off`` and ``shadow`` allow; the calibrated modes require the answer's
    confidence to reach their fitted threshold.  The value is unused beyond
    an emptiness check - the gate is on evidence, not on the answer text.
    """
    mode = mode or gate_mode()
    conf = answer_confidence(support, top_score)
    if mode in ("off", "shadow"):
        return True, conf, 0.0
    thr = GATE_THRESHOLDS[mode]
    ok = conf >= thr
    if mode == "strict":
        # the high-precision subset: a typed name/count answer to a question
        # that is not negated.  Measured on dev, this is the only subset whose
        # precision estimate was above one half.
        try:
            from . import consumer_text as _ct
        except ImportError:
            import consumer_text as _ct
        ok = (ok and not _NEG_Q.search(str(q or ""))
              and _ct.qtype(q) in ("name", "count")
              and type_score(q, Candidate("gate", value)) > 0)
    return bool(str(value or "").strip()) and ok, conf, thr


_STRICT_KINDS = {"date", "money", "duration", "count", "boolean"}


def _norm_short(value):
    s = "".join(ch for ch in str(value or "").lower() if ch.isalnum() or ch.isspace())
    return " ".join(s.split())


def agrees(a, b):
    """Whether two short values are the same answer up to containment."""
    na, nb = _norm_short(a), _norm_short(b)
    if not na or not nb:
        return False
    return na == nb or na in nb or nb in na


def span_choice(q, specialist, reader, support=0.0, evidence=True):
    """The extractive answer, arbitrated between two readers of one evidence set.

    ``specialist`` is the consumer answer after the typed span finalizer;
    ``reader`` is the coverage-gated prose reader's phrase (it carries its
    own support gate).  ``support`` is the fraction of the question the
    specialist's own sentence carries.

    The policy is the type contract, not a preference order: two readers
    that agree are kept at the specialist's exact surface; a lone reader
    answer stands on its gate; a lone specialist answer over the reader's
    own evidence is kept only when it is the strict type the question asked
    for AND its sentence carries at least half the question.  Measured on a
    dev split, a specialist-only phrase there is wrong far more often than
    right, so the default is abstention.
    """
    specialist = specialist or None
    reader = reader or None
    if specialist and reader:
        if agrees(specialist, reader):
            return specialist
        # Measured on a dev split, when the two readers disagree the
        # specialist is right far less often than the gated reader; the
        # specialist wins only when it is the strictly better asked type.
        return (specialist
                if type_score(q, Candidate("specialist", specialist))
                > type_score(q, Candidate("reader", reader)) + 0.5
                else reader)
    if reader:
        return reader
    if specialist:
        if not evidence:
            return specialist
        want = asked_kind(q)
        kind = kind_of(specialist)
        if (want in _STRICT_KINDS and (kind == want
                                       or kind in ("number", "boolean"))
                and support >= 0.5):
            return specialist
        return None
    return None


def record(q, candidates, chosen=None):
    """Append the candidate set to the coverage trace; never raise."""
    try:
        from . import coverage_trace as CT
    except ImportError:
        import coverage_trace as CT
    CT.trace("candidates", q=str(q or "")[:400],
             primary=(candidates[0].as_dict() if candidates else None),
             candidates=[c.as_dict() for c in candidates[1:]],
             chosen=(chosen.source if chosen is not None else None),
             mode=mode())
