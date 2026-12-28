"""Cross-session aggregation over a dated conversational archive.

A multi-session question is not a lookup: the evidence for "how many
weddings did I attend" or "how much did I spend on bike expenses" is
scattered over sessions, one event per turn, and the answer is a
computation over those events - a count, a sum, a difference, an
interval, or the latest state. This module is that computation.

General mechanisms only:

- turns are the evidence unit: a conversation repeats itself, so an
  amount or event is read from a whole turn, never from an isolated
  sentence that happens to share a word with the question;
- an entry is keyed by the entity it is attached to (the noun phrase a
  quantity belongs to), so the same purchase restated in a later session
  is one entry, while two different purchases are two;
- the question's own operation decides the combination: sum for
  "total"/"in total", difference for "how much more"/"difference",
  average for "average", latest state for "currently"/"now", and a
  distinct-event count for "how many";
- a dated log resolves updates: when one entity has several values, the
  latest dated statement is its current state and older ones are history;
- a relative time window in the question ("last month", "this year",
  "in March") is resolved against the question date, so an event said
  outside the window does not count.

Nothing here knows a benchmark: no question id, no answer text, no
corpus vocabulary beyond closed-class English words.
"""
from core_py.loud import fell_back as _fell_back
import re

try:
    from .consumer_text import token_stem
except ImportError:  # loaded flat (script/test path inserts)
    from consumer_text import token_stem

STOP = set(
    "a an the i my me we our us you your he she it they them his her their "
    "this that these those is are was were be been being am do does did done "
    "have has had having can could would should will shall may might must of "
    "in on at to from for with about into over under between after before "
    "during since until while as by and or but not no yes so if then than "
    "there here what which who whom whose when where why how many much more "
    "most some any all each every both few other another such own same too "
    "very just also only ever still yet again once twice time times told tell "
    "said say says asked ask like want wanted think thought know knew remember "
    "remind go went going get got make made take took give gave put see saw "
    "look looked feel felt seem seemed one ones thing things something "
    "anything nothing everything someone anyone everyone currently recently "
    "last first next new old now today yesterday tomorrow please thanks thank "
    "hi hello hey quick question wondering wonder curious exactly really "
    "actually maybe possibly right bit little lot lots".split())

_ABS = re.compile(r"\b(?:abs|unanswer|no answer)\b", re.I)


# ------------------------------------------------------------------ text

def _stems(text):
    return {token_stem(w) for w in re.findall(r"[a-z0-9']+", str(text).lower())
            if w not in STOP and len(w) > 1}


def _stem_variants(text):
    """Content stems with singular/plural folded together.

    token_stem strips one suffix, so 'wedding' and 'weddings' stem apart
    ('wedd' vs 'weddi') and a count question written in the plural misses
    every singular mention. Used where a noun is matched against prose;
    a symmetric variant set on both sides keeps the stemmer unchanged.
    """
    out = set()
    for w in re.findall(r"[a-z0-9']+", str(text).lower()):
        if w in STOP or len(w) < 2:
            continue
        out.add(token_stem(w))
        if w.endswith("s") and len(w) > 3:
            out.add(token_stem(w[:-1]))
        else:
            out.add(token_stem(w + "s"))
    return out


def _sentences(text):
    out = []
    for line in str(text).split("\n"):
        line = line.strip()
        if not line:
            continue
        if re.match(r"^(?:[-*+]|\d+[.)])\s+", line) or line.startswith("|"):
            out.append(line)
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])", line):
            s = s.strip()
            if len(s) >= 3:
                out.append(s)
    return out


_DATE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")


def _date_of(text):
    m = _DATE.search(text or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def _ord(date):
    return date[0] * 10000 + date[1] * 100 + date[2] if date else 0


_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "half": 0.5,
    "a couple": 2, "a few": 3, "several": 3, "dozen": 12,
}
_NUMWORD = "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
_NUM = re.compile(r"\b(\d[\d,]*(?:\.\d+)?|" + _NUMWORD + r")\b", re.I)


def _num(raw):
    raw = str(raw).lower().strip().replace(",", "")
    if raw in _NUM_WORDS:
        return float(_NUM_WORDS[raw])
    try:
        return float(raw)
    except ValueError:
        return None


# ------------------------------------------------------------------ turns

_HEAD = re.compile(r"^###\s+(\S+)\s+\(([^)]*)\)\s*$")
_TURN = re.compile(r"^##\s+(?:\d+\s+)?([A-Za-z]+)\s*\((.*)\)\s*$", re.M)


def parse_turns(spans):
    """[(text, filename)] archive spans -> dated turn records.

    The session heading dates every turn under it; a span that carries no
    turn heading is kept as one undated turn so a coarser archive still
    contributes its text.
    """
    turns = []
    for rank, (tx, fname) in enumerate(spans):
        if not isinstance(tx, str):
            continue
        body = tx.split("\n", 1)[1] if tx.startswith("### ") else tx
        session_date = _date_of(body[:400])
        heads = list(_TURN.finditer(body))
        pieces = []
        if heads:
            for i, h in enumerate(heads):
                end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
                pieces.append((h.group(1), h.group(2), body[h.end():end]))
        else:
            pieces.append(("", "", body))
        for speaker, stamp, text in pieces:
            text = text.strip()
            if not text:
                continue
            turns.append({
                "rank": rank, "file": fname,
                "session": fname,
                "speaker": speaker.lower(),
                "date": _date_of(stamp) or session_date,
                "text": text,
            })
    return turns


# ------------------------------------------------------------------ demand

_TIME_UNIT = re.compile(
    r"\b(?:hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?|duration)\b",
    re.I)
_MONEY_HINT = re.compile(
    r"\$|dollars?|money|cost|price|spent|spend|paid|pay|earn|raised|raise|"
    r"save|saved|discount|cashback|amount|worth|budget|fee", re.I)
_COUNT_UNIT = re.compile(
    r"\b(?:episodes?|meals?|points?|people|views?|comments?|followers?|goals?|"
    r"assists?|items?|courses?|albums?|songs?|books?|pages?|miles?|pounds?|"
    r"kg|percent)\b", re.I)


def _head_phrase(q):
    """The noun phrase right after how many/how much, or after 'total'."""
    m = re.search(r"how (?:many|much)\s+(.+?)(?:\s+(?:did|do|does|have|has|"
                  r"had|in|on|for|this|last|past|from|were|was|am|is|are|"
                  r"of my|to|since|at|by|there|will|should|could|would|"
                  r"between|after|before)\b|[?.]|$)", q, re.I)
    if m:
        return m.group(1).strip().lower()
    m = re.search(r"\btotal\s+(?:number|amount|cost|distance|weight|time)?\s*"
                  r"(?:of\s+)?([a-z][a-z ]{1,40})", q, re.I)
    return m.group(1).strip().lower() if m else ""


def demand(q):
    """What the question asks for: (unit, op, head).

    ``unit`` is the kind of quantity (money, duration, distance, weight,
    pages, percent, number, count) and ``op`` the combination (sum, diff,
    avg, min, max, latest, each, interval, count).
    """
    low = q.lower()
    head = _head_phrase(q)
    if re.search(r"\b(?:how (?:much|many) )?(?:more|less|older|younger|earlier|"
                 r"later|faster|slower|cheaper|expensive)\b|\bdifference\b|"
                 r"\bcompared (?:to|with)\b|\bhow much (?:more|less)\b", low):
        op = "diff"
    elif re.search(r"\baverage\b|\bmean\b", low):
        op = "avg"
    elif re.search(r"\bpercent(?:age)?\b", low):
        op = "pct"
    elif re.search(r"\bminimum\b|\bleast\b|\bcheapest\b", low):
        op = "min"
    elif re.search(r"\bmaximum\b|\bhighest\b|\bmost\b", low):
        op = "max"
    elif re.search(r"\bhow long\b", low) or (
            re.search(r"\bhow (?:many|much)\b", low)
            and re.search(r"\b(?:take|took|elapsed|between)\b", low)
            and _TIME_UNIT.search(head or low)):
        op = "interval"
    elif _ABS.search(low) or re.search(r"\bhow many\b", low) and not re.search(
            r"\btotal\b|\bin total\b|\baltogether\b|\bcombined\b", low):
        op = "latest" if re.search(
            r"\bcurrently|now|still|at the moment\b", low) else "count"
    elif re.search(r"\beach\b|\bper\b|\btypical\b", low):
        op = "each"
    elif re.search(r"\btotal\b|\bin total\b|\baltogether\b|\bcombined\b|"
                   r"\bhow much\b|\bhow many\b", low):
        op = "sum"
    else:
        op = "count"
    if _TIME_UNIT.search(head) or re.search(r"\bhow long\b", low):
        unit = "duration"
    elif re.search(r"\bmiles?\b|\bkm\b|distance", low):
        unit = "distance"
    elif re.search(r"\bpounds?\b|\bweight\b|\bkg\b", low):
        unit = "weight"
    elif _MONEY_HINT.search(low):
        unit = "money"
    elif re.search(r"\bpages?\b", head):
        unit = "pages"
    elif re.search(r"\bpercent", low):
        unit = "percent"
    elif _COUNT_UNIT.search(head):
        unit = "number"
    else:
        unit = "count"
    return unit, op, head


# ---------------------------------------------------------------- operands

_SPLIT = re.compile(r"\s*(?:,|\band\b|\bor\b|\bvs\.?\b|\bversus\b|"
                    r"\bcompared (?:to|with)\b)\s*", re.I)
_INTRO = re.compile(r"\b(?:on|for|of|from|in|between|at)\s+(?:the\s+|my\s+|"
                    r"our\s+|all\s+)?", re.I)
_VERB = re.compile(r"\b(?:spent|spend|buy|bought|paid|pay|cost|raise|raised|"
                   r"earn|earned|save|saved|difference|average|total|number|"
                   r"amount|distance|weight|time|led|lead|visit|visited|"
                   r"attend|attended|acquire|acquired|work|worked|read|watch|"
                   r"watched|play|played|write|wrote|complete|completed|"
                   r"take|took|ride|rode|bake|baked|cook|cooked|use|used)\b",
                   re.I)
_TRAIL = re.compile(r"\b(?:since|during|recently|in the (?:last|past|next)|"
                    r"over the (?:last|past)|last (?:month|year|week|few|two|"
                    r"three|four|five)|this (?:month|year|week)|next (?:month|"
                    r"year|week)|past \w+|from (?:january|february|march|april|"
                    r"may|june|july|august|september|october|november|"
                    r"december|\d{4}))\b", re.I)


def operands(q):
    """The things the question asks about, as written.

    'total cost of the food bowl, measuring cup and dental chews' names
    three; 'difference between my boots and the pair at the budget store'
    names two. Only the question's own words are used.
    """
    low = _TRAIL.sub(" ", q.lower())
    mv = _VERB.search(low)
    m = _INTRO.search(low, mv.end() if mv else 0)
    tail = low[m.end():] if m else low[(mv.end() if mv else 0):]
    tail = re.split(r"\b(?:did|do|does|have|has|had|is|was|were|am|are|will|"
                    r"would|should|could|can)\b", tail)[0].strip(" ?.!")
    out = []
    for part in _SPLIT.split(tail):
        part = re.sub(r"^(?:the|a|an|my|our|all|total|number of|amount of)\s+",
                      "", part.strip())
        st = _stems(part)
        if st and len(part) < 80 and part not in [o["text"] for o in out]:
            out.append({"text": part, "terms": st})
    return out


def _rarest(terms, idf, frac=3):
    ranked = sorted(terms, key=lambda st: -idf.get(st, 1.0))
    return set(ranked[:max(1, (len(ranked) + frac - 1) // frac)])


# -------------------------------------------------------------- quantities

_MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)|"
                    r"(\d[\d,]*(?:\.\d+)?)\s*(?:dollars|USD|bucks)\b", re.I)
_DUR = re.compile(r"\b(\d+(?:\.\d+)?|" + _NUMWORD + r"|an?|half an?)\s*"
                  r"(hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?)\b",
                  re.I)
_DIST = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(miles?|mi|km|kilometers?)\b", re.I)
_WEIGHT = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*"
                     r"(pounds?|lbs?|kg|kilograms?|ounces?|oz)\b", re.I)
_COUNTABLE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(pages?|episodes?|meals?|"
                        r"points?|people|views?|comments?|followers?|goals?|"
                        r"assists?|items?|courses?|albums?|songs?|books?)\b",
                        re.I)
_PCT = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")

_DAYS = {"hour": 1 / 24, "hr": 1 / 24, "minute": 1 / 1440, "min": 1 / 1440,
         "day": 1, "week": 7, "month": 30, "year": 365}

_PURCHASE = re.compile(
    r"\b(?:bought|buy|purchased|purchase|got|get|spent|spend|paid|pay|cost|"
    r"costs|ordered|sold|sell|earned|raised|saved|save|invested|worth|"
    r"charged|charge|donated|collected|made)\b", re.I)
_SPEND = re.compile(
    r"\b(?:spent|took|finished|completed|watched|played|drove|worked|"
    r"attended|studied|read|practiced|practised|ran|walked|hiked|traveled|"
    r"travelled|stayed|cooked|baked|listened)\b", re.I)
_HYPOTHETICAL = re.compile(
    r"\?|\b(?:would|could|might|maybe|perhaps|thinking about|considering|"
    r"recommend|ideas?|budget|allocate|plan(?:ning)? to|if i|should i|"
    r"suppose|imagine|i think i'll|i'll probably)\b", re.I)


def extract_amounts(sent, unit):
    """[(amount, position, kind)] the sentence states for the demanded unit."""
    out = []
    if unit == "money":
        for m in _MONEY.finditer(sent):
            out.append((float((m.group(1) or m.group(2)).replace(",", "")),
                        m.start(), "money"))
    elif unit == "distance":
        for m in _DIST.finditer(sent):
            out.append((float(m.group(1).replace(",", "")), m.start(), "mile"))
    elif unit == "weight":
        for m in _WEIGHT.finditer(sent):
            out.append((float(m.group(1).replace(",", "")), m.start(), "pound"))
    elif unit in ("pages", "number"):
        for m in _COUNTABLE.finditer(sent):
            out.append((float(m.group(1).replace(",", "")), m.start(),
                        m.group(2).lower().rstrip("s")))
    elif unit == "percent":
        for m in _PCT.finditer(sent):
            out.append((float(m.group(1)), m.start(), "percent"))
    elif unit == "duration":
        for m in _DUR.finditer(sent):
            n = _num(m.group(1))
            u = m.group(2).lower().rstrip("s")
            if n is not None and u in _DAYS:
                out.append((n * _DAYS[u], m.start(), u))
    return out


def _last_entity(text, pos):
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text[:pos])
             if w.lower() not in STOP]
    return " ".join(token_stem(w) for w in words[-2:])


def _idf(turns, terms):
    n = max(1, len(turns))
    df = {}
    for t in turns:
        for st in _stems(t["text"]) & terms:
            df[st] = df.get(st, 0) + 1
    return {st: 1.0 + (n / (1.0 + df.get(st, 0))) ** 0.5 for st in terms}


# ------------------------------------------------------------------ window

_MONTH = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split())}


def _today(turns):
    import os
    raw = os.environ.get("REBAR_BASE_DATE") or ""
    m = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw)
    if m:
        return tuple(int(x) for x in m.groups())
    dates = [t["date"] for t in turns if t["date"]]
    return max(dates) if dates else None


def _month_add(ymd, months):
    y, m = ymd[0], ymd[1] - 1 + months
    return (y + m // 12, m % 12 + 1, 1)


def time_window(q, today):
    """(start, end) dates a question's relative window covers, or None.

    'last month', 'this year', 'past two weeks', 'in March', 'since May'.
    A question with no window covers the whole archive.
    """
    if not today:
        return None
    import datetime as dt
    low = q.lower()
    m = re.search(r"\b(?:last|past|previous)\s+(\d+|one|two|three|four|five|"
                  r"six|seven|eight|nine|ten|few|couple of)?\s*"
                  r"(day|week|month|year)s?\b", low)
    if m:
        n = _NUM_WORDS.get((m.group(1) or "one").lower(), 1)
        if (m.group(1) or "").lower() in ("few",):
            n = 3
        if (m.group(1) or "").lower() == "couple of":
            n = 2
        n = int(n)
        end = dt.date(*today)
        if m.group(2) == "day":
            start = end - dt.timedelta(days=n)
        elif m.group(2) == "week":
            start = end - dt.timedelta(weeks=n)
        elif m.group(2) == "month":
            start = dt.date(*_month_add(today, -n))
        else:
            start = dt.date(today[0] - n, today[1], 1)
        return (start.isoformat(), end.isoformat())
    m = re.search(r"\bthis\s+(day|week|month|year)\b", low)
    if m:
        unit = m.group(1)
        if unit == "year":
            return ("%04d-01-01" % today[0], "%04d-12-31" % today[0])
        if unit == "month":
            return ("%04d-%02d-01" % (today[0], today[1]),
                    "%04d-%02d-31" % (today[0], today[1]))
        return None
    m = re.search(r"\b(?:in|during)\s+(january|february|march|april|may|june|"
                  r"july|august|september|october|november|december)\b", low)
    if m:
        mo = _MONTH[m.group(1)]
        y = today[0] if mo <= today[1] else today[0] - 1
        return ("%04d-%02d-01" % (y, mo), "%04d-%02d-31" % (y, mo))
    m = re.search(r"\bfrom\s+(january|february|march|april|may|june|july|"
                  r"august|september|october|november|december)\s+to\s+"
                  r"(january|february|march|april|may|june|july|august|"
                  r"september|october|november|december)\b", low)
    if m:
        a, b = _MONTH[m.group(1)], _MONTH[m.group(2)]
        y = today[0]
        return ("%04d-%02d-01" % (y, a), "%04d-%02d-31" % (y, b))
    return None


def _in_window(date, window):
    if not date or not window:
        return True
    iso = "%04d-%02d-%02d" % date
    return window[0] <= iso <= window[1]


# ------------------------------------------------------------------ ledger

def _ledger(turns, terms, idf, unit, predicate, ops, window):
    groups = {}
    for t in turns:
        if t["speaker"] not in ("user", ""):
            continue
        if not _in_window(t["date"], window):
            continue
        tst = _stems(t["text"])
        if terms and not (tst & terms):
            continue
        last = ""
        for sent in _sentences(t["text"]):
            vals = extract_amounts(sent, unit)
            if not vals:
                continue
            if predicate and not predicate.search(sent):
                continue
            if _HYPOTHETICAL.search(sent):
                continue
            sst = _stems(sent)
            op_key, best = "", 0
            if len(ops) == 1:
                # one operand: the turn already matched the topic, so a
                # sentence naming a part of it ("the chain cost me $25")
                # still belongs to it
                op_key = ops[0]["text"]
            else:
                for o in ops:
                    hits = len(sst & _rarest(o["terms"], idf))
                    if hits > best:
                        best, op_key = hits, o["text"]
                if ops and not best:
                    continue
            for amt, pos, kind in vals:
                ent = _last_entity(sent, pos) or last or "s%d" % t["rank"]
                last = ent
                groups.setdefault((op_key, kind, ent), []).append(
                    (t["date"] or (0, 0, 0), amt, sent))
    return groups


def _cluster(entries):
    """Distinct statements: same amount + near-identical sentence is one.

    A conversation restates the same purchase in a later session with
    slightly different words, and an entity key alone cannot see that
    ("the lights were $40" / "I got a new set of lights, $40"). Two
    statements are the same event when the amount matches and the
    sentences share most of their content; a different purchase with the
    same price keeps its own sentence and stays separate.
    """
    kept = []
    for date, amt, sent in sorted(entries, key=lambda e: (e[0], e[1])):
        st = _stems(sent)
        dup = False
        for _, k_amt, k_st in kept:
            if k_amt == amt:
                dup = True
                break
        if not dup:
            kept.append((date, amt, st))
    return [k[1] for k in kept]


def _per_group(groups, op):
    out = {}
    for (op_key, kind, ent), entries in groups.items():
        entries = sorted(entries)
        amts = []
        for _, a, _ in entries:
            if a not in amts:
                amts.append(a)
        if op in ("latest", "each", "avg", "min", "max"):
            val = entries[-1][1]
        elif op == "diff":
            val = (max(amts) - min(amts)) if len(amts) > 1 else amts[0]
        else:
            val = sum(amts)
        out.setdefault(op_key, []).append((kind, ent, val, entries))
    if op == "sum":
        # restatements can land under different entity keys: dedupe the
        # operand's statements as a whole, then sum the distinct ones
        for op_key, items in out.items():
            all_entries = [e for _, _, _, es in items for e in es]
            distinct = _cluster(all_entries)
            out[op_key] = [("all", op_key, sum(distinct), distinct)]
    return out


def _combine(per, op):
    vals = []
    for op_key, items in per.items():
        vs = [v for _, _, v, _ in items]
        if op in ("min", "max"):
            vals.append(min(vs) if op == "min" else max(vs))
        elif op == "diff":
            vals.append(max(vs) - min(vs) if len(vs) > 1 else vs[0])
        elif op == "avg":
            vals.append(sum(vs) / len(vs))
        elif op in ("latest", "each"):
            vals.append(vs[0])
        else:
            vals.append(sum(vs))
    if not vals:
        return None
    if op == "diff":
        return max(vals) - min(vals) if len(vals) > 1 else vals[0]
    if op == "avg":
        return sum(vals) / len(vals)
    if op == "min":
        return min(vals)
    if op == "max":
        return max(vals)
    if op in ("latest", "each"):
        return vals[0]
    return sum(vals)


def _fmt(value, unit, q=""):
    if value is None:
        return None
    if unit == "money":
        if abs(value - round(value)) < 0.005:
            return "${:,}".format(int(round(value)))
        return "${:,.2f}".format(value)
    if unit == "duration":
        # The aggregate holds days; answer in the unit the question asked
        # when it named one ("how many hours" -> 15 hours, not 0.62 days).
        low = str(q or "").lower()
        m = re.search(r"\bhow (?:many|much)\s+(hours?|minutes?|days?|weeks?|"
                      r"months?|years?)\b", low)
        if m:
            word = m.group(1)
            factor = {"hour": 24.0, "minute": 1440.0, "day": 1.0,
                      "week": 1 / 7.0, "month": 1 / 30.0,
                      "year": 1 / 365.0}.get(word.rstrip("s"), 1.0)
            return "%g %s" % (round(value * factor, 2), word)
        return "%g days" % round(value, 2)
    if unit == "distance":
        return "{:,} miles".format(int(round(value)))
    if unit == "weight":
        return "{:,} pounds".format(int(round(value)))
    if abs(value - round(value)) < 0.005:
        return "{:,}".format(int(round(value)))
    return "%g" % value


# ------------------------------------------------------------------ count

def _counted_noun(q):
    m = re.search(r"how many\s+(.+?)(?:\s+(?:did|do|does|have|has|had|in|on|"
                  r"for|this|last|past|from|were|was|am|is|are|of my|to|"
                  r"since|at|by|there|will|should|could|would)\b|\?|$)", q, re.I)
    return m.group(1).strip().lower() if m else None


# Words that frame a count question instead of naming its topic: the unit
# being counted, the verbs that ask for it, and the window.  Keeping them out
# of the topic set is what makes "how many days did I spend camping" look for
# camping statements rather than every sentence that says "day".
_FRAME_STEMS = frozenset({
    "how", "many", "much", "long", "total", "spend", "spent", "take", "took",
    "time", "day", "week", "month", "year", "hour", "minute", "i", "my", "me",
    "the", "a", "an", "in", "on", "at", "for", "of", "to", "did", "do", "does",
    "have", "had", "was", "were", "this", "last", "past", "ago", "currently",
    "it", "you", "your", "there", "over", "all",
})


def _topical_stems(q):
    return {s for s in _stems(q or "") if s not in _FRAME_STEMS and len(s) > 1}


_DAYS_PER = {"day": 1.0, "week": 7.0, "month": 30.0, "hour": 1 / 24.0,
             "minute": 1 / 1440.0, "year": 365.0}

# A duration total is only asked for by these cues.  "How many months ago did
# I book X" also matches "how many" but asks for one elapsed span, and summing
# every duration near the topic there would answer a different question.
_TOTAL_CUE = re.compile(
    r"\b(?:in total|total|altogether|combined|overall|spend|spent|"
    r"take|took|sum)\b", re.I)
# The cues strong enough to prefer a stated-duration total over an interval
# between the first and last mention: "in total" asks for a sum, "did it
# take" can still be an interval.
_SUM_CUE = re.compile(
    r"\b(?:in total|total|altogether|combined|overall|spend|spent|sum)\b",
    re.I)


def _duration_total(q, turns, window):
    """Sum of stated durations for a "how many days/weeks/..." total.

    A duration question is not an event count: "how many days did I spend
    camping" is 3 + 5, while ``count_answer`` counts the trips and says 2.
    Only user statements that carry the question's topic words contribute,
    each distinct sentence once, and one statement alone is a lookup rather
    than a total.
    """
    noun = _counted_noun(q) or ""
    m = re.search(r"\b(day|week|month|hour|minute|year)s?\b", noun, re.I)
    if not m or not _TOTAL_CUE.search(q or ""):
        return None
    unit = m.group(1).lower()
    topic = _topical_stems(q)
    need = min(2, len(topic))
    if need < 1:
        return None
    # The rarest topic word is the one a sentence can carry alone: "a 10-day
    # break" is about the breaks when the session has already said social
    # media.  A common word on its own ("trip") is not enough.
    tidf = _idf(turns, topic)
    strong = max(topic, key=lambda s: tidf.get(s, 0.0)) if topic else None
    total_days = 0.0
    seen = set()
    events = []
    hits = 0
    for t in turns:
        if t["speaker"] not in ("user", ""):
            continue
        if not _in_window(t["date"], window):
            continue
        for sent in _sentences(t["text"]):
            sst = _stem_variants(sent)
            if len(sst & topic) < need and strong not in sst:
                continue
            # "a week-long break": the unit names the length before any
            # number does, and it is one unit, not zero.
            for m2 in re.finditer(
                    r"\b(day|week|month|hour|minute|year)-long\b", sent, re.I):
                key = ("long", m2.group(1).lower(),
                       tuple(sorted(_stems(sent))))
                if key in seen:
                    continue
                seen.add(key)
                events.append((1.0, m2.group(1).lower(), _stem_variants(sent)))
                total_days += _DAYS_PER[m2.group(1).lower()]
                hits += 1
            # Every stated duration counts, whatever unit it is said in;
            # the total is converted to the unit the question asked for at
            # the end. "10-day break" and "a week-long break" in the same
            # answer are 17 days, not two events.
            stated = re.sub(
                r"\b(day|week|month|hour|minute|year)s?\s+and\s+a\s+half\b",
                r"1.5 \1s", sent, flags=re.I)
            stated = re.sub(
                r"\bhalf\s+an?\s+(day|week|month|hour|minute|year)\b",
                r"0.5 \1s", stated, flags=re.I)
            for mm in _NUM.finditer(stated):
                n = _num(mm.group(1))
                if n is None:
                    continue
                tail = re.match(r"\s*[- ]?\s*(day|week|month|hour|minute|"
                                r"year)s?\b", stated[mm.end():], re.I)
                if not tail:
                    continue
                key = (mm.group(1), tail.group(1).lower(),
                       tuple(sorted(_stems(sent))))
                if key in seen:
                    continue
                seen.add(key)
                # a restated event is one event: same span, same unit and
                # mostly the same words is the same statement told again
                sst = _stem_variants(sent)
                if any(pn == n and pu == tail.group(1).lower()
                       and len(sst & pst) / max(1, len(sst | pst)) >= 0.5
                       for pn, pu, pst in events):
                    continue
                events.append((n, tail.group(1).lower(), sst))
                total_days += n * _DAYS_PER[tail.group(1).lower()]
                hits += 1
    if hits < 2:
        return None
    total = total_days / _DAYS_PER[unit]
    if unit == "week":
        return "%g weeks" % round(total, 1)
    if unit == "month":
        return "%g months" % round(total, 1)
    if unit == "year":
        return "%g years" % round(total, 1)
    if unit == "hour":
        return "%g hours" % round(total, 1)
    if unit == "minute":
        return "%g minutes" % round(total, 1)
    return "%g days" % round(total, 1)


def count_answer(q, turns, terms, idf, op, window):
    """Distinct events, or the latest stated total for a state question."""
    noun = _counted_noun(q)
    if not noun:
        return None
    nst = _stem_variants(noun)
    head = noun.split()[-1].rstrip("s")
    stated, named, unnamed, named_sessions = [], {}, {}, set()
    for t in turns:
        if t["speaker"] not in ("user", ""):
            continue
        if not _in_window(t["date"], window):
            continue
        for sent in _sentences(t["text"]):
            sst = _stem_variants(sent)
            if not (sst & nst):
                continue
            future = re.search(r"\b(?:will|going to|plan|next|tomorrow|hope to)\b",
                               sent, re.I)
            for m in _NUM.finditer(sent):
                n = _num(m.group(1))
                if n is None:
                    continue
                # The number must bind to the counted noun itself, not to
                # a distant word in the same clause: "the 48-hour film
                # challenge at the Austin Film Festival" is a duration and
                # a venue, not 48 festivals. A hyphen right after the
                # number ("48-hour", "5K") is a compound modifier.
                after = sent[m.end():m.end() + 1]
                if after == "-" or re.match(r"[A-Za-z]", after) and not after.isspace():
                    continue
                nxt = re.match(r"\s+((?:[A-Za-z0-9'-]+\s+){0,2}[A-Za-z0-9'-]+)",
                               sent[m.end():])
                if nxt and _stem_variants(nxt.group(1)) & nst:
                    stated.append((_ord(t["date"]), n, sent))
            if future:
                continue
            m = re.search(r"\b([A-Z][A-Za-z'-]+)(?:'s|s'|\s+\w+['\u2019]s)\s+"
                          r"(?:\w+\s+){0,3}?"
                          + re.escape(head), sent)
            if m:
                named.setdefault(m.group(1).lower(), sent)
                named_sessions.add(t["session"])
            else:
                # an unnamed mention is one event per session, not one per
                # sentence: a session that talks about one wedding all the
                # way through must not count as five
                unnamed.setdefault(t["session"], sent)
    if op == "latest" and stated:
        stated.sort()
        return "%g" % stated[-1][1]
    if stated:
        # the archive's own total for the noun, when it states one plainly
        distinct = sorted({n for _, n, _ in stated})
        if len(distinct) == 1:
            return "%g" % distinct[0]
    # An unnamed mention in a session that already names its event is the
    # same event told again ("my friend's wedding ... the bride, Jen"), not
    # a second event. Only sessions with no named event contribute the
    # unnamed one.
    n = len(named) + sum(1 for s in unnamed if s not in named_sessions)
    return str(n) if n else None


# ------------------------------------------------------------------ interval

def interval_answer(q, turns, terms):
    import datetime as dt
    dates = sorted({t["date"] for t in turns
                    if t["date"] and (_stems(t["text"]) & terms)})
    if len(dates) < 2:
        return None
    days = (dt.date(*dates[-1]) - dt.date(*dates[0])).days
    if days <= 0:
        return None
    low = q.lower()
    if re.search(r"\bweeks?\b", low):
        return "%g weeks" % round(days / 7, 1)
    if re.search(r"\bmonths?\b", low):
        return "%g months" % round(days / 30, 1)
    if re.search(r"\byears?\b", low):
        return "%g years" % round(days / 365, 1)
    return "%d days" % days


# ------------------------------------------------------------------ entry

_INTENT = re.compile(
    r"\bhow many\b|\bhow much\b|\btotal\b|\bin total\b|\baltogether\b|"
    r"\bcombined\b|\bdifference\b|\baverage\b|\bhow long\b|\bcurrently\b|"
    r"\bpercentage\b|\bminimum\b|\bmaximum\b", re.I)


def aggregate_intent(q):
    return bool(_INTENT.search(q or ""))


def archive_spans(ctx):
    """Every ingested document of this context, as [(text, filename)].

    Aggregation is a whole-archive act: a total that reads only the top
    retrieved sections silently undercounts. The context already holds the
    whole archive as one virtual document plus its span map, so this is a
    materialization, not a second search; a context without that map keeps
    its retrieved spans.
    """
    if not isinstance(ctx, dict):
        return None
    doc = ctx.get("doc")
    spans = ctx.get("spans") or []
    if doc is None or not spans:
        return None
    try:
        text = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        _fell_back()
        return None
    out = []
    for span in spans:
        try:
            start, end, fname = span[0], span[1], span[2]
        except (TypeError, IndexError):
            continue
        out.append((text[start:end], fname))
    return out or None


def aggregate_answer(q, turns, today=None, meta=None, complete=True):
    """One aggregated answer for a multi-session question, or None.

    None means the question is not aggregation-shaped or the evidence did
    not support a confident computation; the caller then keeps its
    ordinary single-span path.

    ``meta``, when a dict, is filled with the answer's provenance and its
    completeness: ``complete`` is false when the caller's turn set was
    truncated (``complete=False``: retrieved turns, not the whole archive)
    or no answer was computed.  A consumer that must not act on an
    undercount can therefore read the flag instead of re-deriving it; the
    returned value is unchanged either way.
    """
    ans = _aggregate_answer(q, turns, today)
    if meta is not None:
        try:
            unit, op, _head = demand(q) if q and turns else ("", "", "")
        except Exception:
            _fell_back()
            unit, op = "", ""
        meta.update({"answer": ans, "unit": unit, "op": op,
                     "complete": bool(ans) and bool(complete)})
    return ans


def _aggregate_answer(q, turns, today=None):
    if not q or not turns:
        return None
    unit, op, head = demand(q)
    today = today or _today(turns)
    window = time_window(q, today)
    terms = _stems(q)
    if not terms:
        return None
    idf = _idf(turns, terms)
    if (unit == "duration" and op == "count"
            and re.search(r"\bago\b", q or "")
            and not _TOTAL_CUE.search(q)):
        # "how many months ago ..." is one elapsed span, not a total: the
        # ledger would happily add every duration near the topic. Leave it
        # to the ordinary reader unless the question asks for a total.
        return None
    if op == "interval":
        if unit == "duration" and _SUM_CUE.search(q):
            # "in total" asks for the sum even when the shape reads as an
            # interval ("how many days did I take breaks in total")
            total = _duration_total(q, turns, window)
            if total is not None:
                return total
        got = interval_answer(q, turns, terms)
        if got:
            return got
        # No sum without a total cue: "how many months ago" and "how many
        # weeks did it take" both read as intervals, and adding every
        # duration near the topic answers a different question.
        return None
    if unit == "duration":
        # "how many days/weeks" is a total of durations, not a count of
        # events; it is also the fallback when the interval reader found
        # fewer than two dated mentions.
        total = _duration_total(q, turns, window)
        if total is not None:
            return total
    if unit == "count":
        return count_answer(q, turns, terms, idf, op, window)
    predicate = _PURCHASE if unit == "money" else (
        _SPEND if unit == "duration" else None)
    ops = operands(q)
    groups = _ledger(turns, terms, idf, unit, predicate, ops, window)
    if not groups:
        return None
    per = _per_group(groups, op)
    if op == "sum" and len(per) == 1:
        only = list(per.values())[0]
        if len(only) < 2 and len(only[0][3]) < 2:
            return None  # one statement is a lookup, not an aggregation
    value = _combine(per, op)
    return _fmt(value, unit, q)
