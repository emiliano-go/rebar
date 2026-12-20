"""State resolution over the structured ledger: the latest stated value.

A conversation restates a changing quantity: "I've written four short
stories so far" in May, "I've completed seven" in June.  The ordinary reader
is a best-single-span decision, so it can return the May number from a
sentence that scores slightly higher; the archive, however, already knows
which statement is later.

This module reads the ledger's typed entries (the same sidecar the archive
builds at ingest) and returns dated candidates for one question:

* entries are the person's own statements (user speaker, positive polarity);
* a number is a candidate when it sits near one of the question's content
  terms, with extra weight when the asked unit or the counted noun follows
  it ("10 pounds", "7 short stories") and weight falling with distance;
* a recurrence phrase ("every week") is a candidate for "how often";
* the best candidate is the highest-scoring one, ties broken by date.

It is a candidate generator, not a verdict: ``best_state`` returns one dated
row and the caller decides whether a later statement may replace an answer.
It never looks anything up and never sees the gold.
"""
import re

_NUMWORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
            "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
            "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w.])")
_YEAR = re.compile(r"^(?:19|20)\d\d$")
_REC = re.compile(r"\b(every (?:day|week|month|year|other week)|daily|weekly|"
                  r"monthly|yearly|once a (?:day|week|month)|twice a "
                  r"(?:day|week|month))\b", re.I)
_OFTEN = re.compile(r"\bhow often\b", re.I)
_TOTAL = re.compile(r"\b(?:in total|total|altogether|combined|overall|sum)\b",
                    re.I)
_UNITS = {
    "money": r"\$|dollars?|bucks|euros?",
    "weight": r"pounds?|lbs?|kg|kilograms?|ounces?|oz",
    "distance": r"miles?|km|kilometers?",
    "duration": r"days?|weeks?|months?|years?|hours?|minutes?",
}


def _stems(text):
    try:
        from .consumer_aggregate import _stems as f
    except ImportError:
        from consumer_aggregate import _stems as f
    return f(text)


def _topical_stems(q):
    try:
        from .consumer_aggregate import _topical_stems as f
    except ImportError:
        from consumer_aggregate import _topical_stems as f
    return f(q)


def _demand(q):
    try:
        from .consumer_aggregate import demand, _counted_noun
    except ImportError:
        from consumer_aggregate import demand, _counted_noun
    unit, op, _head = demand(q)
    counted = (_counted_noun(q) or "").split()
    return unit, op, (counted[-1].rstrip("s") if counted else "")


def _tight(text, pos, end, terms):
    """Distance from one number to the nearest matched question term."""
    low = text.lower()
    best = 99
    for st in terms:
        for m in re.finditer(re.escape(st), low):
            best = min(best, abs(m.start() - pos), abs(m.end() - end))
    return best


def _numbers(text, terms):
    """[(surface, position)] numbers near a matched term in one entry text."""
    out = []
    low = text.lower()
    for m in _NUM.finditer(text):
        raw = m.group(1)
        if _YEAR.match(raw):
            continue
        before = text[max(0, m.start() - 12):m.start()]
        if re.search(r"\d[-/]$", before) or re.match(r"^[-/]\d", text[m.end():]):
            continue
        if not any(st in low[max(0, m.start() - 45):m.end() + 45]
                   for st in terms):
            continue
        out.append((raw, m.start()))
    for word, _value in _NUMWORD.items():
        for m in re.finditer(r"\b%s\b" % word, low):
            if any(st in low[max(0, m.start() - 45):m.end() + 45]
                   for st in terms):
                out.append((word, m.start()))
    return out


def _entry_text(entry):
    text = " ".join(str(entry.get(k) or "") for k in
                    ("subject", "attribute", "predicate", "value"))
    span = entry.get("evidence_span") or {}
    if isinstance(span, dict):
        text += " " + str(span.get("text") or "")
    return text


def state_rows(q, led):
    """Every dated candidate this question's ledger entries state.

    A row is ``{"date", "value", "score", "kind"}``.  ``date`` is the
    entry's ISO day (the day the statement was made), so a caller can tell
    whether a candidate is newer than the answer it would replace.
    """
    if not led:
        return []
    try:
        from . import ledger as LED
    except ImportError:
        import ledger as LED
    if isinstance(led, dict):
        led = LED.LedgerIndex.from_dict(led)
    terms = _topical_stems(q)
    if not terms:
        return []
    unit, _op, noun = _demand(q)
    unit_rx = re.compile(_UNITS.get(unit, r"(?!)"), re.I)
    often = bool(_OFTEN.search(q or ""))
    out = []
    for entry in getattr(led, "entries", []) or []:
        if entry.get("speaker") not in ("", "user"):
            continue
        if int(entry.get("polarity", 1)) <= 0:
            continue
        text = _entry_text(entry)
        if not (_stems(text) & terms):
            continue
        date = str(entry.get("date") or "")
        if often:
            for m in _REC.finditer(text):
                out.append({"date": date, "value": m.group(1),
                            "score": 3.0, "kind": "recurrence"})
            continue
        for raw, pos in _numbers(text, terms):
            end = pos + len(raw)
            tail = text[end:end + 24]
            unit_hit = int(bool(unit_rx.search(tail)))
            noun_hit = int(bool(noun) and noun in _stems(tail))
            score = 3 * unit_hit + 2 * noun_hit + 1.0 / (
                1 + _tight(text, pos, end, terms))
            out.append({"date": date, "value": raw, "score": score,
                        "kind": str(entry.get("kind") or "")})
    return out


def best_state(q, led):
    """The highest-scoring dated candidate, or None.

    Score first, then date: a later restatement of the same quantity wins,
    while a later unrelated number ("3 months ago" in a weight question)
    does not, because it lacks the unit/noun match that carries the score.
    """
    rows = state_rows(q, led)
    if not rows:
        return None
    rows.sort(key=lambda r: (r["score"], r["date"], r["value"]))
    return rows[-1]
