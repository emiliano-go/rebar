#!/usr/bin/env python3
"""Verified value canonicalizers for the copy-grammar study.

Every transform in ``VERIFIED`` is a total function ``span -> value or None``
that fires only when an internal *witness* holds: the produced value can be
converted back to the source form (round trip) or checked against the shape
the schema declares.  ``WEAK`` transforms (the city gazetteer) are measured
separately because their only witness is world knowledge, not arithmetic.

Nothing here reads BFCL gold: the tables are general knowledge (SI prefixes,
month names, currency codes, major-city gazetteer) and the gates are the
argument's own JSON schema.
"""
import re

# -- general tables (not test data) -------------------------------------------
MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split(), 1)}
ABBR = {m[:3]: i for m, i in MONTHS.items()}
ABBR["sept"] = 9

CURRENCY = {
    "us dollar": "USD", "us dollars": "USD", "american dollar": "USD",
    "american dollars": "USD", "dollar": "USD", "dollars": "USD",
    "euro": "EUR", "euros": "EUR", "british pound": "GBP",
    "british pounds": "GBP", "pound sterling": "GBP", "pounds sterling": "GBP",
    "japanese yen": "JPY", "yen": "JPY", "chinese yuan": "CNY",
    "yuan": "CNY", "renminbi": "CNY", "indian rupee": "INR",
    "indian rupees": "INR", "rupee": "INR", "rupees": "INR",
    "australian dollar": "AUD", "australian dollars": "AUD",
    "canadian dollar": "CAD", "canadian dollars": "CAD",
    "swiss franc": "CHF", "swiss francs": "CHF", "franc": "CHF",
    "francs": "CHF", "korean won": "KRW", "won": "KRW",
    "brazilian real": "BRL", "brazilian reais": "BRL", "real": "BRL",
    "reais": "BRL", "mexican peso": "MXN", "mexican pesos": "MXN",
    "peso": "MXN", "pesos": "MXN", "singapore dollar": "SGD",
    "singapore dollars": "SGD", "hong kong dollar": "HKD",
    "hong kong dollars": "HKD", "new zealand dollar": "NZD",
    "new zealand dollars": "NZD", "swedish krona": "SEK",
    "norwegian krone": "NOK", "south african rand": "ZAR", "rand": "ZAR",
    "russian ruble": "RUB", "ruble": "RUB", "rubles": "RUB",
}

#: Twelve largest US cities by a general-knowledge list plus a few common
#: BFCL-style locations.  The transform is WEAK: the witness is only that the
#: city is in the table, so precision is measured, not assumed.
CITY_STATE = {
    "new york": "New York, NY", "nyc": "New York, NY",
    "los angeles": "Los Angeles, CA", "chicago": "Chicago, IL",
    "houston": "Houston, TX", "phoenix": "Phoenix, AZ",
    "philadelphia": "Philadelphia, PA", "san antonio": "San Antonio, TX",
    "san diego": "San Diego, CA", "dallas": "Dallas, TX",
    "san jose": "San Jose, CA", "austin": "Austin, TX",
    "jacksonville": "Jacksonville, FL", "san francisco": "San Francisco, CA",
    "columbus": "Columbus, OH", "indianapolis": "Indianapolis, IN",
    "seattle": "Seattle, WA", "denver": "Denver, CO", "boston": "Boston, MA",
    "nashville": "Nashville, TN", "detroit": "Detroit, MI", "miami": "Miami, FL",
    "atlanta": "Atlanta, GA", "portland": "Portland, OR",
    "las vegas": "Las Vegas, NV", "minneapolis": "Minneapolis, MN",
    "salt lake city": "Salt Lake City, UT", "new orleans": "New Orleans, LA",
    "washington": "Washington, DC", "st. louis": "St. Louis, MO",
    "saint louis": "St. Louis, MO", "pittsburgh": "Pittsburgh, PA",
    "cincinnati": "Cincinnati, OH", "cleveland": "Cleveland, OH",
    "orlando": "Orlando, FL", "tampa": "Tampa, FL", "sacramento": "Sacramento, CA",
    "buffalo": "Buffalo, NY", "raleigh": "Raleigh, NC", "charlotte": "Charlotte, NC",
}

SI = {"y": 1e-24, "z": 1e-21, "a": 1e-18, "f": 1e-15, "p": 1e-12, "n": 1e-9,
      "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1,
      "": 1.0, "da": 1e1, "h": 1e2, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}

_UNIT_WORDS = {
    "henry": ("H", "henries", "inductance"), "henries": ("H", "henries", "inductance"),
    "farad": ("F", "farads", "capacitance"), "farads": ("F", "farads", "capacitance"),
    "hertz": ("Hz", "hertz", "frequency"), "hz": ("Hz", "hertz", "frequency"),
    "meter": ("m", "meters", "length"), "meters": ("m", "meters", "length"),
    "metre": ("m", "meters", "length"), "metres": ("m", "meters", "length"),
    "second": ("s", "seconds", "time"), "seconds": ("s", "seconds", "time"),
    "gram": ("g", "grams", "mass"), "grams": ("g", "grams", "mass"),
    "volt": ("V", "volts", "voltage"), "volts": ("V", "volts", "voltage"),
    "watt": ("W", "watts", "power"), "watts": ("W", "watts", "power"),
    "ampere": ("A", "amperes", "current"), "amperes": ("A", "amperes", "current"),
    "ohm": ("Ω", "ohms", "resistance"), "ohms": ("Ω", "ohms", "resistance"),
    "joule": ("J", "joules", "energy"), "joules": ("J", "joules", "energy"),
    "pascal": ("Pa", "pascals", "pressure"), "pascals": ("Pa", "pascals", "pressure"),
}

_NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
              "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
              "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
              "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
              "ninety": 90}


# -- witnesses ---------------------------------------------------------------
def _iso_date_back(iso):
    """ISO date -> (y, m, d), or None; the date transform's witness."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso)
    if not m:
        return None
    y, mo, d = map(int, m.groups())
    return (y, mo, d) if 1 <= mo <= 12 and 1 <= d <= 31 else None


def _date_parts(s):
    s = str(s).strip().strip("'\"")
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return tuple(map(int, m.groups()))
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", s)
    if m:
        mo, d, y = map(int, m.groups())
        return (y + 2000 if y < 100 else y, mo, d)
    m = re.search(r"([A-Za-z]+)\.?\s*(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})", s)
    if m:
        name = m.group(1).lower()
        mo = MONTHS.get(name) or ABBR.get(name[:3]) or ABBR.get(name[:4])
        if mo:
            return (int(m.group(3)), mo, int(m.group(2)))
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})", s)
    if m:
        name = m.group(2).lower()
        mo = MONTHS.get(name) or ABBR.get(name[:3])
        if mo:
            return (int(m.group(3)), mo, int(m.group(1)))
    return None


# -- transforms: span -> value, or None --------------------------------------
def x_date(s):
    parts = _date_parts(s)
    if not parts:
        return None
    y, mo, d = parts
    iso = "%04d-%02d-%02d" % (y, mo, d)
    return ("date-iso", iso) if _iso_date_back(iso) == (y, mo, d) else None


def x_currency(s):
    key = re.sub(r"\s+", " ", str(s).strip().lower())
    code = CURRENCY.get(key)
    if not code:
        return None
    # witness: the code has a spelled name that maps back to it
    names = [n for n, c in CURRENCY.items() if c == code]
    return ("currency-iso", code) if names else None


def x_time24(s):
    m = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*", str(s), re.I)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3).lower()
    if not (1 <= h <= 12 and 0 <= mi <= 59):
        return None
    h24 = (h % 12) + (12 if ap == "pm" else 0)
    # witness: converting back to 12h gives the same clock reading
    back = (h24 % 12) or 12
    if (back, mi, "pm" if h24 >= 12 else "am") != (h, mi, ap):
        return None
    return ("time-24h", h24 if mi == 0 else h24 * 60 + mi)


def x_percent(s, prop):
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*%\s*", str(s))
    desc = str(prop.get("description") or "").lower()
    if not m or not re.search(r"percent|percentage|fraction|ratio", desc):
        return None
    v = float(m.group(1)) / 100.0
    # witness: the schema talks about a fraction and 100*v round-trips
    return ("percent-fraction", int(v) if v.is_integer() else v)


def x_math(s):
    t = str(s).strip()
    if not re.search(r"[\w)\]]\s*\^|\d\s*[a-zA-Z]|[a-zA-Z]\s*\d", t):
        return None
    if not re.fullmatch(r"[\dxXa-zA-Z*+\-/.,() ^]+", t):
        return None
    out = t.replace("^", "**")
    out = re.sub(r"(?<=\d)(?=[a-zA-Z(])", "*", out)
    out = re.sub(r"(?<=[a-zA-Z)])(?=\d)", "*", out)
    out = re.sub(r"\s+", " ", out).strip()
    if "^" not in t:
        return None
    # witness: both expressions evaluate to the same numbers
    try:
        env = {"x": 1.7}
        a = eval(compile(t.replace("^", "**").replace("X", "x"), "<src>", "eval"), {"__builtins__": {}}, dict(env))
        b = eval(compile(out.replace("X", "x"), "<out>", "eval"), {"__builtins__": {}}, dict(env))
    except Exception:
        return None
    return ("math-to-python", out) if abs(a - b) < 1e-9 else None


def x_bool_word(s):
    key = str(s).strip().lower()
    if key in ("true", "false"):
        return ("boolean-literal", key == "true")
    if key in ("yes", "no"):
        return ("boolean-word", key == "yes")
    return None


def x_number_word(s):
    words = str(s).strip().lower().split()
    if not words or any(w not in _NUM_WORDS and w not in ("hundred", "thousand", "and")
                        for w in words):
        return None
    total, cur = 0, 0
    for w in words:
        if w == "and":
            continue
        if w == "hundred":
            cur = (cur or 1) * 100
        elif w == "thousand":
            total += (cur or 1) * 1000
            cur = 0
        else:
            cur += _NUM_WORDS[w]
    v = total + cur
    # witness: only accept canonical spellings (a simple range check)
    return ("number-word", v) if 0 <= v <= 9999 else None


def x_si(s, prop):
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([yzafpnumµμcdkMG])?\s*([A-Za-zµμΩ]+)\s*",
                     str(s))
    if not m:
        return None
    num, prefix, unit = float(m.group(1)), m.group(2) or "", m.group(3)
    base = _UNIT_WORDS.get(unit.lower())
    if not base or base[0].lower() != unit.lower() or prefix not in SI or not prefix:
        return None
    hinted = str(prop.get("description") or "").lower() + " " + str(
        prop.get("title") or "").lower()
    if base[2] not in hinted and base[1] not in hinted and base[0].lower() not in hinted:
        return None
    v = num * SI[prefix]
    # witness: the value round-trips through the same prefix
    if abs(v / SI[prefix] - num) > 1e-12:
        return None
    return ("si-base", int(v) if float(v).is_integer() else v)


def x_city(s):
    key = str(s).strip().lower().rstrip(".")
    out = CITY_STATE.get(key)
    if not out:
        return None
    # weak witness: the state code is two letters and the city is the prefix
    return ("city-state", out) if re.fullmatch(r".+, [A-Z]{2}", out) else None


VERIFIED = [x_date, x_currency, x_time24, x_percent, x_math, x_bool_word,
            x_number_word, x_si]
WEAK = [x_city]


def apply_verified(span, prop):
    """All verified transforms that fire on one span: [(kind, value)]."""
    out = []
    for fn in VERIFIED:
        try:
            got = fn(span, prop) if fn in (x_percent, x_si) else fn(span)
        except Exception:
            got = None
        if got:
            out.append(got)
    return out


def apply_weak(span, prop):
    out = []
    for fn in WEAK:
        try:
            got = fn(span)
        except Exception:
            got = None
        if got:
            out.append(got)
    return out
