"""The semantic surface of an answer: the value a question asked for, in the
form the question asked for it.

``answer_render`` keeps an answer's own words and removes page furniture.
This module reads the interrogative as well: the question says which KIND of
value it wants (a count, a duration, an amount, a percentage, a date, a
weekday, a time, a name, a place) and which unit it asked in ("how many
weeks", "how much money").  The answer is then realised in that shape: its
measure is converted when the question asked another unit and the
conversion is exact, its currency or percentage is written the unambiguous
way, and a paragraph is reduced to the one span that answers the question.

Every rule is about interrogatives, units and number surfaces in general.
Nothing here is specific to a dataset, a question id or an expected answer:
the module never sees a reference answer, and it declines to rewrite when
the question and the answer do not give it enough to decide.  Every function
is idempotent, so a realised answer is returned unchanged.

The rendering conventions are the ones that are unambiguous in a written
answer: currency carries its symbol and thousands separators, a percentage
carries ``%``, a unit agrees in number with its value, and a duration asked
in weeks is answered in weeks when the conversion is exact.
"""
import re

# ---- words and numbers -------------------------------------------------

_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety")
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000}
_WORD_VALUE = {w: i for i, w in enumerate(_ONES)}
_WORD_VALUE.update({w: i * 10 for i, w in enumerate(_TENS) if w})
_WORD_VALUE.update(_SCALES)
_NUM_WORD = "|".join(_WORD_VALUE)


def words_to_number(text):
    """The integer a spelled-out cardinal names ('twenty-five' -> 25)."""
    total = current = 0
    for word in re.split(r"[-\s]+", str(text).lower()):
        if not word or word == "and":
            continue
        value = _WORD_VALUE.get(word)
        if value is None:
            return None
        if word in _SCALES:
            total += (current or 1) * value
            current = 0
        else:
            current += value
    return total + current


def number_to_words(value):
    """The cardinal spelling of a non-negative integer."""
    n = int(value)
    if n < 0:
        return str(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (("-" + _ONES[n % 10]) if n % 10 else "")
    if n < 1000:
        return (_ONES[n // 100] + " hundred"
                + ((" " + number_to_words(n % 100)) if n % 100 else ""))
    if n < 1000000:
        return (number_to_words(n // 1000) + " thousand"
                + ((" " + number_to_words(n % 1000)) if n % 1000 else ""))
    return str(n)


# ---- units -------------------------------------------------------------

# (dimension, canonical unit) for every alias.  Single-letter aliases are
# deliberately absent: '80D camera' is a model number, not 80 days.
_UNIT = {}
for _names, _dim, _unit in (
        (("second", "seconds", "sec", "secs"), "time", "second"),
        (("minute", "minutes", "min", "mins"), "time", "minute"),
        (("hour", "hours", "hr", "hrs"), "time", "hour"),
        (("day", "days"), "time", "day"),
        (("week", "weeks", "wk", "wks"), "time", "week"),
        (("month", "months", "mo", "mos"), "calendar", "month"),
        (("year", "years", "yr", "yrs"), "calendar", "year"),
):
    for _name in _names:
        _UNIT[_name] = (_dim, _unit)

_BASE = {"time": {"second": 1, "minute": 60, "hour": 3600, "day": 86400,
                  "week": 604800},
         "calendar": {"month": 1, "year": 12}}

_UNIT_ALT = "|".join(sorted(_UNIT, key=len, reverse=True))
# The unit must be a separate word and must not run into a following number
# ("2 days 3 hours" is two measures, not one unit).
_QUANTITY = re.compile(
    r"(?<![\w.-])(?P<n>\d[\d,]*(?:\.\d+)?)\s+(?P<u>%s)\b(?!\s*[\d.])"
    % _UNIT_ALT, re.I)


def _number(raw):
    try:
        return float(str(raw).replace(",", ""))
    except ValueError:
        return None


def _plain(value):
    """A number as a person writes it: no trailing zeros, no exponent."""
    if value is None:
        return ""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return ("%.4f" % value).rstrip("0").rstrip(".")


class Quantity:
    """One measure in a text: value, unit, where it was written."""

    __slots__ = ("value", "unit", "dim", "start", "end", "raw")

    def __init__(self, value, unit, dim, start, end, raw):
        self.value, self.unit, self.dim = value, unit, dim
        self.start, self.end, self.raw = start, end, raw

    def __repr__(self):
        return "Quantity(%s %s)" % (_plain(self.value), self.unit)


def quantities(text):
    """Every measure in text, in order (digit forms only: a spelled number
    is the answer's own wording and is not rewritten)."""
    found = []
    for match in _QUANTITY.finditer(text):
        value = _number(match.group("n"))
        unit = match.group("u").lower()
        if value is None or unit not in _UNIT:
            continue
        dim, canon = _UNIT[unit]
        found.append(Quantity(value, canon, dim, match.start(), match.end(),
                              match.group(0)))
    return found


def convert(value, from_unit, to_unit):
    """Exact conversion inside one dimension, or None when it is not exact.

    Months and years convert to each other; days and weeks convert to each
    other; a month never becomes days, because 30 is an average, not a fact.
    A result that is not a clean number (13 days asked in weeks is 1.857)
    is refused: a rounded duration is a different claim.
    """
    src = _UNIT.get(str(from_unit or "").lower())
    dst = _UNIT.get(str(to_unit or "").lower())
    if not src or not dst or src[0] != dst[0]:
        return None
    base = _BASE[src[0]]
    converted = value * base[src[1]] / base[dst[1]]
    # A whole number or a half is exact enough to write; 158.4 minutes
    # (from an approximate 2.64 hours) would dress a rounding up as a fact.
    if abs(converted - round(converted)) > 1e-9 \
            and abs(converted * 2 - round(converted * 2)) > 1e-9:
        return None
    return round(converted, 1)


def measure(value, unit):
    """A value and unit as a written measure: '2 weeks', '1 day'."""
    if not unit:
        return _plain(value)
    plural = unit if unit.endswith("s") else unit + (
        "s" if abs(value - 1) > 1e-9 else "")
    return "%s %s" % (_plain(value), plural)


# ---- money, percent, dates, times, weekdays ----------------------------

_CUR_SYMBOL = {"$": "$", "€": "€", "£": "£"}
# 'pounds' alone is a weight; it is money only when it says sterling or GBP.
_CUR_WORD = {"dollar": "$", "dollars": "$", "usd": "$", "buck": "$",
             "bucks": "$", "euro": "€", "euros": "€", "eur": "€",
             "gbp": "£"}
_MONEY = re.compile(
    r"(?:(?P<sym>[$€£])\s*(?P<n1>\d[\d,]*(?:\.\d+)?)"
    r"|(?P<code>USD|EUR|GBP)\s*(?P<n3>\d[\d,]*(?:\.\d+)?)"
    r"|(?P<n2>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<cur>dollars?|bucks|usd|euros?|eur|gbp|pounds?\s+sterling))", re.I)


def _grouped(number):
    raw = str(number).replace(",", "")
    try:
        value = float(raw)
    except ValueError:
        return raw
    if value.is_integer():
        return "{:,}".format(int(value))
    whole, _, frac = raw.partition(".")
    return "{:,}".format(int(whole)) + ("." + frac if frac else "")


def money_amounts(text):
    """Every amount in text as ('$1,250', start, end), symbol first."""
    out = []
    for match in _MONEY.finditer(text):
        if match.group("sym"):
            sym, number = match.group("sym"), match.group("n1")
        elif match.group("code"):
            sym = {"USD": "$", "EUR": "€", "GBP": "£"}[match.group("code").upper()]
            number = match.group("n3")
        else:
            word = match.group("cur").lower()
            if word.startswith("pound") and "sterling" in word:
                sym = "£"
            else:
                sym = _CUR_WORD.get(word.split()[0], "$")
            number = match.group("n2")
        out.append((sym + _grouped(number), match.start(), match.end()))
    return out


_PERCENT = re.compile(
    r"(?<![\w.])(?P<n>\d+(?:\.\d+)?)\s*(?:percent|pct\b|%)", re.I)


def percents(text):
    """Every percentage as ('20%', start, end)."""
    return [(_plain(float(m.group("n"))) + "%", m.start(), m.end())
            for m in _PERCENT.finditer(text)]


_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?", re.I)
_WEEKDAY = re.compile(
    r"\b(?:mon|tues?|wed(?:nes)?|thur?s?|fri|sat(?:ur)?|sun)(?:day|sday|day)?\b",
    re.I)
_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
_MONTH_RE = "|".join(_MONTHS)
_DATE_PATTERNS = (
    re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b"),
    re.compile(r"\b(?:%s)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?" % _MONTH_RE,
               re.I),
    re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:%s)(?:,?\s+\d{4})?" % _MONTH_RE,
               re.I),
)


def dates(text):
    """Date-like spans as written, in order."""
    out = []
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            if any(match.start() < e and s < match.end() for _, s, e in out):
                continue
            out.append((match.group(0), match.start(), match.end()))
    return sorted(out, key=lambda item: item[1])


def times(text):
    """Clock times as written, in order."""
    return [(m.group(0), m.start(), m.end()) for m in _TIME.finditer(text)]


def weekdays(text):
    """Weekday names as written, in order."""
    return [(m.group(0), m.start(), m.end()) for m in _WEEKDAY.finditer(text)]


# ---- the question's shape ----------------------------------------------

_MONEY_Q = re.compile(
    r"\b(?:how much\b(?![\s\w]*\b(?:time|long)\b)"
    r".*\b(?:pay|paid|spend|spent|cost|earn|raise|donate|save|owe|charge"
    r"|price|money)\b"
    r"|how much (?:money|was|were|is|does|do)\b|price|cost of|how expensive"
    r"|dollars?|income|salary|budget|fee|fare)\b", re.I | re.S)
_PERCENT_Q = re.compile(r"\bpercent\b|%|\bpercentage\b", re.I)
_COUNT_Q = re.compile(
    r"\bhow many\b|\bhow often\b|\bnumber of\b|\btimes did\b|\bcount\b", re.I)
_DURATION_Q = re.compile(
    r"\bhow long\b|\bhow many (?:days|weeks|months|years|hours|minutes|"
    r"seconds)\b|\bhow much time\b|\bhow old\b", re.I)
_WEEKDAY_Q = re.compile(r"\b(?:what|which) day of the week\b|\bwhat weekday\b",
                        re.I)
_DATE_Q = re.compile(
    r"^\s*when\b|\bwhat date\b|\bwhat day\b|\bwhich (?:day|month|year)\b"
    r"|\bwhat year\b|\bwhat month\b|\bhow long ago\b|\bsince when\b", re.I)
_TIME_Q = re.compile(r"\bwhat time\b|\bwhich time\b|\bwhat hour\b", re.I)
_NAME_Q = re.compile(
    r"^\s*who\b|\bwhose\b|\bname of\b|\bwhat is my \w+ called\b"
    r"|\bwhat(?:'s| is) the name\b|\bhandle\b|\busername\b", re.I)
_PLACE_Q = re.compile(
    r"^\s*where\b|\bwhich (?:city|country|place|state|store|restaurant)\b"
    r"|\bwhat city\b|\bwhat country\b", re.I)
_PREF_Q = re.compile(
    r"\bprefer\b|\bwould you recommend\b|\brecommend\b|\bsuggest\b"
    r"|\bwhat (?:do|should) i\b.*\b(?:like|enjoy|want)\b", re.I)
_YESNO_Q = re.compile(
    r"^\s*(?:did|do|does|have|has|had|is|are|was|were|can|could|will|would|"
    r"should|am)\b", re.I)
_LIST_Q = re.compile(r"\bwhat are\b|\bwhich ones\b|\blist\b|\bwhat (?:items|"
                     r"things|places|people|events|ways)\b", re.I)
_ASKED_UNIT = re.compile(
    r"\bhow (?:many|much|long)\s+(?:more\s+)?(?P<u>%s)\b"
    r"|\b(?P<u2>%s)\s+(?:ago|before|after|in total|did|have|had)\b"
    % (_UNIT_ALT, _UNIT_ALT), re.I)


def question_shape(question):
    """{'kind': ..., 'unit': ...} for an interrogative.

    The order is the one the interrogative itself implies: a question that
    names a measure ("how many weeks") asks for a duration even when the
    topic word is 'money'; a 'when' question asks for a date; a 'who' for a
    name.  ``unit`` is the unit the question asked in, or None.
    """
    q = str(question or "")
    asked = _ASKED_UNIT.search(q)
    unit = None
    if asked:
        raw = (asked.group("u") or asked.group("u2") or "").lower()
        unit = _UNIT.get(raw, (None, raw))[1] if raw else None
    if _WEEKDAY_Q.search(q):
        kind = "weekday"
    elif _TIME_Q.search(q):
        kind = "time"
    elif _DATE_Q.search(q):
        kind = "date"
    elif _PERCENT_Q.search(q):
        kind = "percent"
    elif _MONEY_Q.search(q):
        kind = "money"
    elif _DURATION_Q.search(q):
        kind = "duration"
    elif _COUNT_Q.search(q):
        kind = "count"
    elif _NAME_Q.search(q):
        kind = "name"
    elif _PLACE_Q.search(q):
        kind = "place"
    elif _PREF_Q.search(q):
        kind = "preference"
    elif _YESNO_Q.search(q):
        kind = "yesno"
    elif _LIST_Q.search(q):
        kind = "list"
    else:
        kind = "unknown"
    return {"kind": kind, "unit": unit}


# ---- finding a value of the asked kind ---------------------------------

_KIND_SPANS = {
    "money": money_amounts,
    "percent": percents,
    "date": dates,
    "time": times,
    "weekday": weekdays,
}


def kind_spans(text, kind):
    """Typed spans of the asked kind: [(text, start, end, unit)]."""
    if kind in _KIND_SPANS:
        return [(v, s, e, None) for v, s, e in _KIND_SPANS[kind](text)]
    if kind in ("duration", "count"):
        return [(q.raw, q.start, q.end, q.unit) for q in quantities(text)]
    return []


def _best_span(text, kind, unit, question):
    """The span of the asked kind that best answers question, or None.

    Every span of the kind is a candidate; the ranking prefers the asked unit
    (an exact conversion is worth more than another unit), then the span
    whose words the question also uses, then the shorter span - a value, not
    the sentence around it.  A tie between different values is a refusal:
    two values are not better than one.
    """
    spans = kind_spans(text, kind)
    if not spans:
        return None
    qwords = {w for w in re.findall(r"[a-z0-9]+", str(question or "").lower())
              if len(w) > 2}
    scored = []
    for raw, start, end, span_unit in spans:
        score = 0.0
        if unit and span_unit:
            if span_unit == unit:
                score += 3
            else:
                q = quantities(raw)
                if q and convert(q[0].value, span_unit, unit) is not None:
                    score += 2
        words = set(re.findall(r"[a-z0-9]+", raw.lower()))
        score += len(words & qwords)
        score -= max(0, len(raw.split()) - 6) * 0.1
        scored.append((score, raw, start, end, span_unit))
    scored.sort(key=lambda item: -item[0])
    best = scored[0]
    if len(scored) > 1 and scored[1][0] == best[0] and scored[1][1] != best[1]:
        return None
    return best


def _render_span(raw, span_unit, shape):
    """A chosen span in the asked unit, when the conversion is exact."""
    unit = shape.get("unit")
    if span_unit and unit and span_unit != unit:
        q = quantities(raw)
        if q:
            converted = convert(q[0].value, span_unit, unit)
            if converted is not None:
                return measure(converted, unit)
    return raw


# A place answer is the place, not the sentence that led to it: "stay on
# Oahu" is Oahu, "Denver soon" is Denver.  Only a leading verb/preposition and
# a trailing time adverb are removed; a name that merely starts with a
# capital is untouched.
_PLACE_TRAIL = re.compile(
    r"\s+(?:soon|now|currently|yesterday|today|tomorrow|later|again|"
    r"next week|last week|this week)\b.*$", re.I)
# A place answer often carries the companions it was visited with ("Paris
# with my family"), which is not part of the place name. Only a companion
# phrase introduced by "with" is removed; "in Australia" can be part of an
# institution's name and stays.
_PLACE_COMPANION = re.compile(
    r"\s+(?:with|together with)\s+(?:my|our|his|her|their|the|a|an)?\s*"
    r"(?:family|friends?|parents?|kids?|children|wife|husband|partner|"
    r"sister|brother|mom|mum|dad|mother|father|colleagues?)\b.*$", re.I)
# A place answer can carry the event's date ("Xfinity Center on June 15th")
# or a clock time; the date is when, not where.
_PLACE_WHEN = re.compile(
    r"\s+(?:on\s+(?:(?:the\s+)?(?:monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday)|january|february|march|april|may|june|july|august|"
    r"september|october|november|december|\d{1,2})(?:[ ,]+\d{1,4})?|"
    r"at\s+\d{1,2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?|"
    r"(?:last|this|next)\s+(?:weekend|week|month|year))\b.*$", re.I)
# A purpose phrase after the location ("under my bed for storage") is not
# part of where the object is.
_PLACE_PURPOSE = re.compile(
    r"\s+for\s+(?:storage|safekeeping|safety|keeping|now)\b.*$", re.I)
_PLACE_LEAD = re.compile(
    r"^(?:i\s+)?(?:am\s+|was\s+|will\s+be\s+)?"
    r"(?:stay(?:ing)?|went|go|going|moved|moving|live|living|located|based)?"
    r"\s*(?:on|in|at|to|from)?\s+", re.I)


def _place_value(text):
    """A place answer without the clause that introduced it.  Idempotent."""
    out = _PLACE_TRAIL.sub("", text.strip())
    if out:
        text = out
    out = _PLACE_COMPANION.sub("", text)
    if out:
        text = out
    out = _PLACE_WHEN.sub("", text)
    if out:
        text = out
    out = _PLACE_PURPOSE.sub("", text)
    if out:
        text = out
    out = _PLACE_LEAD.sub("", text)
    return out or text


# The question already anchors a possessive ("the narrator receiving their
# new phone case"), so an answer that echoes it back is saying it twice:
# the determiner is the neutral form.  A possessive the question never used
# is content and stays.
_POSSESSIVE = re.compile(r"\b(my|your|their|our|his|her)\b", re.I)


def _echoed_possessive(text, question):
    """Replace a possessive the question already used with 'the'."""
    q = str(question or "")
    def one(match):
        word = match.group(1)
        if re.search(r"\b%s\b" % re.escape(word), q, re.I):
            return "the"
        return word
    return _POSSESSIVE.sub(one, text)


# A "how many <noun>" question names the thing it counts, so in a paragraph
# the measure that answers it is the number followed by that noun ("38
# subjects").  The noun must not be a unit - a duration question is handled by
# the unit path - and the number may not be the upper end of a range.
_COUNT_NOUN = re.compile(r"\bhow many\s+(?:more\s+)?([a-z]+)", re.I)


def _count_noun(question):
    match = _COUNT_NOUN.search(str(question or ""))
    if not match:
        return None
    word = match.group(1).lower()
    if word in _UNIT:
        return None
    return word.rstrip("s") or None


def _count_span(text, question):
    """'38 subjects' inside a paragraph, for a 'how many subjects' question."""
    noun = _count_noun(question)
    if not noun:
        return None
    match = re.search(r"(?<![\d.-])\b(\d[\d,]*(?:\.\d+)?)\s+(%s\w*)\b"
                      % re.escape(noun), text, re.I)
    return match.group(0) if match else None


# ---- realisation -------------------------------------------------------

_HANDLE = re.compile(r"@[\w.]+")


def canonical_form(text):
    """Surface rules that hold for every answer, whatever the question.

    Currency carries its symbol and grouping, a percentage its sign, a
    computational aside after the value is not part of it, and whitespace is
    one space.  The answer's own words and numbers are not rewritten.
    Idempotent.
    """
    if not isinstance(text, str):
        return text
    s = text.strip()
    if not s:
        return text
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\u00a0", " ").replace("\u2019", "'")
    s = re.sub(r"\s*\((?:sum of|total of|average of|avg of|difference of|"
               r"i\.e\.|that is)[^)]*\)\s*$", "", s, flags=re.I)
    for value, start, end in reversed(money_amounts(s)):
        s = s[:start] + value + s[end:]
    for value, start, end in reversed(percents(s)):
        s = s[:start] + value + s[end:]
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    return " ".join(s.split())


def realize(value, question="", evidence=()):
    """The answer to question, realised in the shape the question asked.

    The value is never replaced by a different value: the function only
    chooses which of the value's own forms to show, converts its unit when
    the question asked another unit and the conversion is exact, and pulls
    out the typed span when the value is a paragraph around it.  A short
    answer that already has the asked shape is returned unchanged.
    """
    if not isinstance(value, str):
        return value
    shape = question_shape(question)
    kind = shape["kind"]
    s = canonical_form(value)
    # A short answer is a value, and its possessive is content ("my sister",
    # "under my bed"); only a prose answer echoes the question's possessive
    # as the neutral article.
    if len(str(s).split()) >= 5 and kind in ("unknown", "what"):
        s = _echoed_possessive(s, question)
    if not s or kind in ("unknown", "preference", "yesno", "list"):
        return s
    if kind == "name" and re.search(r"\b(?:handle|username|account)\b",
                                   str(question), re.I):
        handle = _HANDLE.search(s)
        if handle:
            return handle.group(0)
    if kind == "place":
        s = _place_value(s)
    spans = kind_spans(s, kind)
    short = len(s.split()) <= 6
    if kind == "count" and not short:
        span = _count_span(s, question)
        if span:
            return span
    if spans:
        # A short answer already has the asked shape: only its unit is
        # converted, in place, so qualifiers ("each way", "ago") survive.
        if short:
            if len(spans) == 1 and shape["unit"] \
                    and spans[0][3] and spans[0][3] != shape["unit"]:
                converted = _render_span(spans[0][0], spans[0][3], shape)
                if converted != spans[0][0]:
                    return (s[:spans[0][1]] + converted + s[spans[0][2]:])
            return s
        if kind in ("money", "percent", "date", "time", "weekday",
                    "duration"):
            best = _best_span(s, kind, shape["unit"], question)
            if best:
                return _render_span(best[1], best[4], shape)
        return s
    # A paragraph with no span of the asked kind is not made shorter here:
    # cutting it would keep a sentence and drop the value it was about.
    return s
