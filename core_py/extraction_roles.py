"""Role-based fallback extraction for string call arguments."""
import re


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
        m = re.search(r"\bfrom\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
        m = re.search(r"\bbetween\s+" + cap + r"\s+and\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
    if end:
        m = re.search(r"\bto\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
        m = re.search(r"\bbetween\s+" + cap + r"\s+and\s+" + cap, text)
        if m:
            return (clean(m.group(2)), m.start(2), m.end(2))
    if toks & {"location", "place", "city", "address", "state",
               "country", "region", "poi", "geographic", "habitat"}:
        m = re.search(r"\b(?:in|at|near)\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
        # a habitat or region is an ordinary noun: "in forest"
        m = re.search(r"\b(?:in|at|near)\s+"
                      r"(?!the\b|a\b|an\b|my\b|your\b)"
                      r"([a-z][a-z-]{2,})\b", text)
        if m:
            return (m.group(1), m.start(1), m.end(1))
    if toks & {"artist", "singer", "band", "author", "writer",
               "director", "actor", "actress", "performer", "composer",
               "creator", "company", "organization", "brand"}:
        m = re.search(r"\b(?:by|from)\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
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
        m = re.search(r"\b(?:at|in|near|to)\s+" + cap, text)
        if m:
            return (clean(m.group(1)), m.start(1), m.end(1))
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
            r"|(?:in|within)\s+\d+\s+(?:minutes?|hours?|days?|weeks?"
            r"|months?|years?)"
            r"|\d+\s+(?:minutes?|hours?|days?|weeks?|months?|years?)"
            r"\s+from now"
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
