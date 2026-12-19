"""Role-based fallback extraction for string call arguments."""
import re

# Connectors that stay inside a name: "Monument of Lihula", "Young at Heart".
_NAME_CONNECT = {"of", "in", "the", "and", "at", "de", "van", "der", "da",
                 "du", "la", "le", "for", "on", "to", "a", "an"}

# Written numbers a duration can start with: "one minute from now".
_WN = ("zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven"
       "|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
       "|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety")
_NUM_ALT = r"(?:\d+|%s)" % _WN


def name_at(s, keep_punct=False):
    """The capitalized name run at the start of s, connectors kept.

    "Monument of Lihula" is one name: a lowercase connector (and any
    determiner after it) belongs to the run when a capitalized word follows.
    The old ASCII cap pattern stopped at the first lowercase word, so a
    place named with "of" was cut to its first word.

    keep_punct keeps the source spelling between the tokens: a place is
    "New York, USA", and joining its words with spaces loses the comma
    that makes it the name a caller wrote.
    """
    toks = list(re.finditer(r"[A-Za-z\u00c0-\u024f][\w.'&:/-]*", s or ""))
    if not toks or not toks[0].group(0)[0].isupper():
        return ""
    words = [toks[0].group(0)]
    last = 0
    k = 1
    while k < len(toks):
        w = toks[k].group(0)
        if w[0].isupper():
            words.append(w)
            last = k
            k += 1
            continue
        if w.lower() in _NAME_CONNECT:
            j = k
            while j < len(toks) and toks[j].group(0).lower() in _NAME_CONNECT:
                j += 1
            if j < len(toks) and toks[j].group(0)[0].isupper():
                words.extend(t.group(0) for t in toks[k:j + 1])
                last = j
                k = j + 1
                continue
        break
    if keep_punct:
        return s[toks[0].start():toks[last].end()].strip()
    return " ".join(words)


def _after(text, cue, keep_punct=False):
    """(name, start, end) for the name run after the cue pattern, or None."""
    m = re.search(cue, text, re.I)
    if not m:
        return None
    rest = text[m.end():]
    v = name_at(rest, keep_punct=keep_punct)
    if not v:
        return None
    start = m.end() + len(rest) - len(rest.lstrip())
    return (v, start, start + len(v))


def _clean(v):
    v = v.strip(" ,;")
    if v.endswith(".") and not re.search(r"[A-Z]\.$", v):
        v = v.rstrip(".")
    return v


def role_value(anchor, text):
    """Role fallback for string fields: origin/destination, locations,
    named agents and venues, substances, and explicit date/time words."""
    low = anchor.lower()
    toks = set(re.split(r"[_ ]+", low))

    def clean(v):
        # a sentence boundary ends the name: "Texas. Don't return ..." is
        # Texas, not "Texas. Don't" (an abbreviation's period stays)
        v = re.split(r"(?<=[a-z])\.\s+(?=[A-Z])", v.strip())[0]
        v = v.strip(" ,;")
        if v.endswith(".") and not re.search(r"[A-Z]\.$", v):
            v = v.rstrip(".")
        return v

    cap = (r"([A-Z][A-Za-z0-9.'-]*"
           r"(?:\s*,\s*[A-Z][A-Za-z0-9.'-]*)?"
           r"(?:\s+[A-Z][A-Za-z0-9.'-]*){0,3}"
           r"(?:\s+(?:river|city|county|park|street|road|avenue|square"
           r"|museum|hotel|restaurant|airport|station|beach|mountain"
           r"|island|lake|ocean|sea|valley|desert|forest|province|state"
           r"|country))?)")
    start = bool(toks & {"start", "origin", "from", "source",
                         "departure", "begin", "starting"})
    end = bool(toks & {"end", "destination", "dest", "target",
                       "arrival", "ending"})
    if start:
        m = re.search(r"\bfrom\s+", text, re.I)
        if m:
            # "from Lisbon to Porto" names two roles: the origin ends where
            # the next one begins.
            seg = re.split(r"\b(?:to|and)\b", text[m.end():], maxsplit=1)[0]
            v = name_at(seg, keep_punct=True)
            if v:
                return (_clean(v), m.end(), m.end() + len(v))
        m = re.search(r"\bbetween\s+", text, re.I)
        if m:
            seg = re.split(r"\band\b", text[m.end():], maxsplit=1)[0]
            v = name_at(seg, keep_punct=True)
            if v:
                return (_clean(v), m.end(), m.end() + len(v))
    if end:
        m = re.search(r"\bto\s+", text, re.I)
        if m:
            seg = re.split(r"\b(?:from|and)\b", text[m.end():], maxsplit=1)[0]
            v = name_at(seg, keep_punct=True)
            if v:
                return (_clean(v), m.end(), m.end() + len(v))
        m = re.search(r"\bbetween\s+", text, re.I)
        if m and re.search(r"\band\s+", text[m.end():], re.I):
            ma = re.search(r"\band\s+", text[m.end():], re.I)
            base = m.end() + ma.end()
            v = name_at(text[base:], keep_punct=True)
            if v:
                return (_clean(v), base, base + len(v))
    if toks & {"location", "place", "city", "address", "state",
               "country", "region", "poi", "geographic", "habitat"}:
        m = re.search(r"\b(?:in|at|near)\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
        got = _after(text, r"\b(?:in|at|near)\s+")
        if got:
            return (_clean(got[0]), got[1], got[2])
        # a habitat or region is an ordinary noun: "in forest"
        m = re.search(r"\b(?:in|at|near)\s+"
                      r"(?!the\b|a\b|an\b|my\b|your\b)"
                      r"([a-z][a-z-]{2,})\b", text)
        if m:
            return (m.group(1), m.start(1), m.end(1))
    if toks & {"artist", "singer", "band", "author", "writer",
               "director", "actor", "actress", "performer", "composer",
               "creator"}:
        # A person is introduced by who made or performed the work, not
        # by where the data came from: "movies starring Leonardo
        # DiCaprio ... from IMDB" is DiCaprio, never IMDB.
        got = _after(text, r"\b(?:by|starring|featuring|performed by"
                      r"|directed by|written by)\s+")
        if got:
            return (_clean(got[0]), got[1], got[2])
    if toks & {"company", "organization", "brand", "publisher",
               "manufacturer", "maker"}:
        got = _after(text, r"\b(?:by|from|at|of)\s+")
        if got:
            return (_clean(got[0]), got[1], got[2])
    if toks & {"substance", "material", "chemical", "element",
               "compound", "metal", "gas", "liquid", "solution"}:
        m = re.search(
            r"\bof\s+(?:(?:a|an|the)\s+)?"
            r"(?:[\d.,]+\s*[a-z]*\s+)?([a-z][a-z-]+)", text, re.I)
        if m:
            return (m.group(1).strip(" ,.;"), m.start(1), m.end(1))
    if toks & {"restaurant", "hotel", "venue", "store", "shop",
               "museum", "library", "park", "airport", "station",
               "school", "hospital", "clinic", "cafe", "bar",
               "theater", "theatre"}:
        got = _after(text, r"\b(?:at|in|near|to)\s+")
        if got:
            return (_clean(got[0]), got[1], got[2])
    if toks & {"date", "timerange", "time_range", "daterange",
               "date_range", "start_date", "end_date", "day",
               "weekday", "month"}:
        m = re.search(
            r"\b(?:today|tomorrow|yesterday|tonight"
            r"|now|the day after tomorrow"
            r"|this\s+(?:morning|afternoon|evening|weekend|week|month"
            r"|year|spring|summer|autumn|fall|winter)"
            r"|next\s+(?:week|weekend|month|year|monday|tuesday"
            r"|wednesday|thursday|friday|saturday|sunday|january"
            r"|february|march|april|may|june|july|august|september"
            r"|october|november|december)"
            r"|monday|tuesday|wednesday|thursday|friday|saturday"
            r"|sunday|weekend"
            r"|(?:in|within)\s+" + _NUM_ALT +
            r"\s+(?:minutes?|hours?|days?|weeks?|months?|years?)"
            r"|" + _NUM_ALT +
            r"\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\s+from now"
            r"|\d{1,2}(?::\d{2})?\s*(?:am|pm)"
            r"|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten"
            r"|eleven|twelve)\s*(?:am|pm)"
            r"|(?:january|february|march|april|may|june|july|august"
            r"|september|october|november|december)\s+\d{1,2}"
            r"(?:,?\s+\d{4})?"
            r"|\d{1,2}/\d{1,2}/\d{2,4})\b", text, re.I)
        if m:
            return (m.group(0).strip(" ,.;"), m.start(), m.end())
        m = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
        if m:
            return (m.group(0), m.start(), m.end())
    if toks & {"transportation", "transport", "transit", "mode"}:
        m = re.search(r"\b(train|bus|car|plane|flight|subway|metro|bike"
                      r"|walk|taxi|ferry|boat|ship)\b", text, re.I)
        if m:
            return (m.group(1).lower(), m.start(1), m.end(1))
    if toks & {"time", "start_time", "end_time", "time_from", "time_to"}:
        m = re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", text, re.I)
        if m:
            return (m.group(0).strip(" ,.;"), m.start(), m.end())
    return None


def currency_roles(text):
    """{'base': code, 'target': code} for a conversion sentence.

    "convert 200 US dollars to British Pounds" holds USD and wants GBP;
    "current cost in British Pounds if I need to convert 200 US dollars"
    says the same thing with the wanted currency first. An explicit
    from/to pair is the strongest statement, then the convert frame, then
    the order the currencies appear.
    """
    from core_py.currency_words import _TOKEN_RE, currency_code
    low = (text or "").lower()
    mentions = []
    for tok in _TOKEN_RE.finditer(text or ""):
        code = currency_code(tok.group(0))
        if code:
            mentions.append((code, tok.start(), tok.end()))
    ded = []
    for m in mentions:
        if ded and ded[-1][0] == m[0]:
            continue
        ded.append(m)
    roles = {}
    if not ded:
        return roles
    mto = re.search(r"\bto\b", low)
    mfrom = re.search(r"\bfrom\b", low)
    if mfrom and mto and mto.start() > mfrom.start():
        before = [m for m in ded if m[1] < mto.start()]
        after = [m for m in ded if m[1] >= mto.start()]
        if before:
            roles["base"] = before[-1][0]
        if after:
            roles["target"] = after[0][0]
    mc = re.search(r"\bconvert(?:ed|ing)?\b", low)
    if mc:
        after_c = [m for m in ded if m[1] >= mc.end()]
        if after_c:
            roles.setdefault("base", after_c[0][0])
        # the wanted currency is named after in/to, before or after convert
        for m in ded:
            if m[0] in roles.values():
                continue
            lead = low[:m[1]]
            if re.search(r"\b(?:in|to|into)\s+[^,;.]*$", lead):
                roles.setdefault("target", m[0])
                break
    if "base" not in roles:
        roles["base"] = ded[0][0]
    if "target" not in roles:
        for m in ded:
            if m[0] != roles["base"]:
                roles["target"] = m[0]
                break
    return roles


def currency_value(text):
    """(code, start, end) for the first currency named in text, or None.

    The currency table is the rules layer's own vocabulary (currency_words),
    shared with the currency tool rather than duplicated."""
    from core_py.currency_words import _TOKEN_RE, currency_code
    for tok in _TOKEN_RE.finditer(text or ""):
        code = currency_code(tok.group(0))
        if code:
            return (code, tok.start(), tok.end())
    return None
