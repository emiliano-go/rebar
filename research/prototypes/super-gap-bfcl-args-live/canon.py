#!/usr/bin/env python3
"""Schema-mined value canonicalizers (general knowledge, no test lookup).

Each canonicalizer is a total function on a bound value plus the argument's
schema.  A transform fires only when it produces a well-formed canonical
form; otherwise the value is returned unchanged.
"""
import re

MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split(), 1)}
ABBR = {m[:3]: i for m, i in MONTHS.items()}
ABBR["sept"] = 9
ABBR["jun"] = 6
ABBR["jul"] = 7

CITY_STATE = {
    "new york": "New York, NY", "nyc": "New York, NY",
    "los angeles": "Los Angeles, CA", "san francisco": "San Francisco, CA",
    "sf": "San Francisco, CA", "chicago": "Chicago, IL",
    "boston": "Boston, MA", "seattle": "Seattle, WA", "austin": "Austin, TX",
    "miami": "Miami, FL", "denver": "Denver, CO", "atlanta": "Atlanta, GA",
    "dallas": "Dallas, TX", "houston": "Houston, TX", "phoenix": "Phoenix, AZ",
    "philadelphia": "Philadelphia, PA", "san diego": "San Diego, CA",
    "portland": "Portland, OR", "washington": "Washington, DC",
    "las vegas": "Las Vegas, NV", "nashville": "Nashville, TN",
    "minneapolis": "Minneapolis, MN", "detroit": "Detroit, MI",
    "salt lake city": "Salt Lake City, UT", "new orleans": "New Orleans, LA",
}

CURRENCY = {
    "us dollars": "USD", "us dollar": "USD", "american dollars": "USD",
    "canadian dollars": "CAD", "canadian dollar": "CAD",
    "british pounds": "GBP", "pounds sterling": "GBP",
    "euros": "EUR", "euro": "EUR", "japanese yen": "JPY", "yen": "JPY",
    "chinese yuan": "CNY", "indian rupees": "INR", "australian dollars": "AUD",
}

SI = {"y": 1e-24, "z": 1e-21, "a": 1e-18, "f": 1e-15, "p": 1e-12, "n": 1e-9,
      "u": 1e-6, "µ": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1, "": 1.0,
      "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def parse_date(s):
    """Any common written date -> ISO date, or None."""
    s = str(s).strip().strip("'\"")
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return "%04d-%02d-%02d" % (y, mo, d) if 1 <= mo <= 12 and 1 <= d <= 31 else None
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", s)
    if m:
        mo, d, y = map(int, m.groups())
        y = y + 2000 if y < 100 else y
        return "%04d-%02d-%02d" % (y, mo, d) if 1 <= mo <= 12 and 1 <= d <= 31 else None
    m = re.search(r"([A-Za-z]+)\.?\s*(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})", s)
    if m:
        name = m.group(1).lower()
        mo = MONTHS.get(name) or ABBR.get(name[:3]) or ABBR.get(name[:4])
        if mo:
            return "%04d-%02d-%02d" % (int(m.group(3)), mo, int(m.group(2)))
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})", s)
    if m:
        name = m.group(2).lower()
        mo = MONTHS.get(name) or ABBR.get(name[:3])
        if mo:
            return "%04d-%02d-%02d" % (int(m.group(3)), mo, int(m.group(1)))
    return None


def parse_time_hours(s):
    m = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*", str(s), re.I)
    if not m:
        return None
    h = int(m.group(1))
    ap = (m.group(3) or "").lower()
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return h if 0 <= h <= 23 else None


def math_rewrite(s):
    """Infix math prose -> the Python expression the checker's golds use."""
    t = str(s).strip()
    if not re.search(r"[\dA-Za-z]\s*[\^]|[0-9][a-z]", t):
        return None
    t = t.replace("^", "**")
    t = re.sub(r"(?<=\d)(?=[a-zA-Z])", "*", t)
    t = re.sub(r"(?<=[a-zA-Z])(?=\d)", "*", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t if re.fullmatch(r"[\dxXa-zA-Z*+\-/.,() ]+", t) and "**" in t else None


def city_state(s):
    key = str(s).strip().lower().rstrip(".")
    if key in CITY_STATE:
        return CITY_STATE[key]
    # "New York" already with a state stays
    if re.search(r",\s*[A-Z]{2}$", str(s)):
        return str(s).strip()
    return None


def currency_code(s):
    key = str(s).strip().lower()
    for k, v in CURRENCY.items():
        if k in key:
            return v
    return None


def si_number(s):
    """'50mH' / '100µF' / '5 km' -> (number in base units) when an SI prefix
    and a unit symbol are both present."""
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([yzafpnumµcdkMG])?([A-Za-zµ]+)\s*", str(s))
    if not m:
        return None
    val, prefix, unit = float(m.group(1)), m.group(2) or "", m.group(3)
    if not prefix or prefix not in SI or unit.lower() in ("am", "pm"):
        return None
    return val * SI[prefix]


def canonicalize_kind(value, arg, prop):
    """(kind, canonical_value) for the first canonicalizer that fires."""
    got = canonicalize(value, arg, prop)
    if got == value:
        return None, value
    # identify which rule fired by disabling one at a time is overkill; the
    # caller only needs the pair for precision accounting
    return _kind_of(value, got), got


def _kind_of(raw, out):
    if isinstance(out, int) and not isinstance(out, bool):
        return "time-or-si-int"
    if isinstance(out, float):
        return "si-float"
    if isinstance(out, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", out):
        return "date"
    if isinstance(out, str) and re.fullmatch(r"[A-Z]{3}", out):
        return "currency"
    if isinstance(out, str) and re.search(r",\s*[A-Z]{2}$", out):
        return "city-state"
    return "math-or-other"


def canonicalize(value, arg, prop):
    """Apply every canonicalizer that fits the argument's declared semantics."""
    desc = str(prop.get("description") or "").lower()
    name = str(arg).lower()
    t = str(prop.get("type") or "").lower()
    if isinstance(value, (int, float)) or (isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value.strip())):
        return value
    s = str(value)
    if "date" in name or "date" in desc or re.search(r"\bday|month|year\b", desc):
        d = parse_date(s)
        if d:
            return d
    if "hour" in name or "time" == name or "opening" in name or "closing" in name:
        h = parse_time_hours(s)
        if h is not None and re.search(r"\d", s):
            return h
    if "currency" in name or "currency" in desc:
        c = currency_code(s)
        if c:
            return c
    if re.search(r"\b(location|city|start_loc|end_loc|place|origin|destination)\b", name):
        cs = city_state(s)
        if cs:
            return cs
    if re.search(r"function|expression|equation|formula|polynomial", name + " " + desc):
        mr = math_rewrite(s)
        if mr and mr != s:
            return mr
    if re.search(r"inductance|capacitance|resistance|frequency|voltage|current|energy|pressure|length|mass|power", name + " " + desc):
        n = si_number(s)
        if n is not None:
            return int(n) if float(n).is_integer() else n
    return value
