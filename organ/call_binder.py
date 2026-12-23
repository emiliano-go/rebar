"""Argument binding organ: reconcile a tool call against the query's spans.

The extraction pass reads a sentence into typed spans (a place, a number with
its unit, an enumeration, a literal).  This organ owns the *decision* half:
which span belongs to which declared argument, whether an already-bound value
is trustworthy, and how a bound value is normalized to the argument's type.

It is deliberately deterministic and lexicon-light.  Nothing here knows about
one benchmark's functions; the lexicons are general English units, street
words, months and connective words.

Public API
----------
``bind_fields(candidates, fields, accept, ...)``
    Core binder.  ``candidates`` are typed span dicts, ``fields`` the declared
    argument names, ``accept`` maps a field to the span kinds it may take.
    Returns ``{"bindings", "corrections", "pruned", "abstained"}``.

``bind_arguments(query, fields, parameters, partial=None, ...)``
    Convenience wrapper: read the query's spans and bind them to a JSON
    Schema-shaped parameter block.  This is the entry point an external
    harness (e.g. the BFCL runner) can call without knowing the extraction
    pipeline.

``EXTRA_READERS``
    Span readers this organ contributes to the sentence reader set: street
    addresses, generic ``City, Region`` places, structured literals,
    percentages, money with a magnitude suffix, month names, output formats
    and joined enumerations.

Span shape
----------
A candidate is a dict with ``kind``, ``value``, ``start``, ``end`` and
``score``; readers may add evidence keys (``unit``, ``key``, ``src`` ...).
A binding decision never mutates a candidate.
"""
import ast
import json
import re


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

#: General English unit words grouped by the physical quantity they measure.
#: A field that asks for a time and a span that says "seconds" agree; a span
#: that says "Hz" does not, and that disagreement is worth more than a
#: positional tie-break.
UNIT_FAMILIES = {
    "time": {
        "s", "sec", "secs", "second", "seconds", "ms", "min", "mins",
        "minute", "minutes", "h", "hr", "hrs", "hour", "hours", "day",
        "days", "week", "weeks", "month", "months", "year", "years",
    },
    "frequency": {"hz", "hertz", "khz", "mhz", "ghz", "rpm"},
    "length": {
        "m", "meter", "meters", "metre", "metres", "km", "kilometer",
        "kilometers", "cm", "centimeter", "centimeters", "mm",
        "millimeter", "millimeters", "mi", "mile", "miles", "ft", "foot",
        "feet", "in", "inch", "inches", "yard", "yards", "nm",
    },
    "mass": {"kg", "g", "gram", "grams", "lb", "lbs", "pound", "pounds",
             "ton", "tons", "mg", "ounce", "ounces"},
    "temperature": {"c", "celsius", "f", "fahrenheit", "k", "kelvin",
                    "degree", "degrees"},
    "magnetic": {"tesla", "gauss", "t", "mt"},
    "voltage": {"v", "volt", "volts", "mv", "kv"},
    "current": {"a", "amp", "amps", "ampere", "amperes", "ma"},
    "resistance": {"ohm", "ohms", "kohm", "mohm"},
    "power": {"w", "watt", "watts", "kw", "mw"},
    "energy": {"j", "joule", "joules", "kj", "cal", "calorie",
               "calories", "kwh"},
    "pressure": {"pa", "pascal", "kpa", "bar", "atm", "psi"},
    "speed": {"mph", "kph", "km/h", "m/s"},
    "angle": {"radian", "radians", "rad", "degree", "degrees"},
    "percent": {"%", "percent", "pct"},
    "money": {"$", "dollar", "dollars", "usd", "eur", "euro", "euros",
              "£", "€", "yen", "rupees", "inr"},
    "volume": {"l", "liter", "liters", "ml", "gallon", "gallons"},
    "data": {"b", "kb", "mb", "gb", "tb", "byte", "bytes"},
}

_UNIT_OF_WORD = {}
for _family, _words in UNIT_FAMILIES.items():
    for _w in _words:
        _UNIT_OF_WORD.setdefault(_w.lower(), _family)
del _family, _words, _w

#: Field-name/anchor words that ask for one quantity.  ``rate`` is left out
#: on purpose: an interest rate is a fraction, not a frequency.
_FIELD_FAMILY_WORDS = {
    "time": {"time", "duration", "wait", "timeout", "delay", "interval",
             "age", "period", "elapsed", "seconds", "minutes", "hours",
             "days", "weeks", "months", "years", "year"},
    "frequency": {"frequency", "freq", "hertz", "hz"},
    "length": {"distance", "length", "radius", "height", "width", "depth",
               "size", "altitude", "elevation", "area"},
    "mass": {"weight", "mass"},
    "temperature": {"temperature", "temp"},
    "magnetic": {"magnetic", "field", "flux"},
    "voltage": {"voltage", "potential"},
    "current": {"current", "amperage"},
    "power": {"power", "wattage"},
    "energy": {"energy", "work"},
    "pressure": {"pressure"},
    "speed": {"speed", "velocity"},
    "angle": {"angle", "rotation", "theta"},
    "percent": {"percent", "percentage", "probability", "confidence",
                "ratio", "fraction", "rate", "level"},
    "money": {"price", "cost", "amount", "budget", "fee", "total", "money",
              "payment", "salary", "spent", "revenue", "income", "capital",
              "gain", "loss", "investment"},
    "volume": {"volume", "capacity"},
    "data": {"bytes", "size_kb"},
}

#: Words that mean the argument holds a bare fraction (0.95), not a percent
#: figure (95): a probability or a rate is written as a percentage but stored
#: as a fraction.
_FRACTION_WORDS = {"probability", "confidence", "ratio", "fraction",
                   "percentage", "percent", "p_value", "significance",
                   "alpha"}


def unit_family(word):
    """The quantity a unit word measures, or None."""
    w = str(word or "").strip().lower().rstrip(".")
    if not w:
        return None
    if w in _UNIT_OF_WORD:
        return _UNIT_OF_WORD[w]
    # a plural or a degree sign is the same unit
    if w.endswith("s") and w[:-1] in _UNIT_OF_WORD:
        return _UNIT_OF_WORD[w[:-1]]
    if w in ("°", "º"):
        return "angle"
    return None


def field_family(field, anchor=""):
    """The quantity a field's own name (or anchor) asks for, or None."""
    words = set(re.findall(r"[a-z]+", (str(field) + " " +
                                      str(anchor)).lower().replace("_", " ")))
    for family, cues in _FIELD_FAMILY_WORDS.items():
        if words & cues:
            return family
    return None


def wants_fraction(field, anchor=""):
    words = set(re.findall(r"[a-z]+", (str(field) + " " +
                                      str(anchor)).lower().replace("_", " ")))
    return bool(words & _FRACTION_WORDS)


def measure_system(meta):
    """Whether a ``unit`` argument names a measurement system, not a unit.

    A BMI call's ``unit`` is "metric" or "imperial"; the "cm" beside the
    height is the height's unit, not this argument's value.
    """
    desc = str((meta or {}).get("description") or "").lower()
    return bool(re.search(r"\bsystem\b|metric|imperial", desc))


# ---------------------------------------------------------------------------
# numbers, money, percents
# ---------------------------------------------------------------------------

_MAGNITUDE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6,
              "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9,
              "trillion": 1e12}

_NUMBER_RE = re.compile(
    r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def number_value(value):
    """A number a value states (int/float passthrough), or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    m = _NUMBER_RE.fullmatch(str(value).strip())
    if not m:
        return None
    raw = m.group(0).replace(",", "")
    num = float(raw)
    return int(num) if num.is_integer() else num


def _scaled_number(raw, suffix):
    num = number_value(raw)
    if num is None:
        return None
    mul = _MAGNITUDE.get(str(suffix or "").strip().lower())
    if not mul:
        return num
    val = num * mul
    return int(val) if float(val).is_integer() else val


# ---------------------------------------------------------------------------
# span readers (contributed to the sentence reader set)
# ---------------------------------------------------------------------------

_STREET_WORDS = (
    "street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|way"
    "|court|ct|place|pl|square|sq|terrace|parkway|pkwy|highway|hwy"
)
#: A capitalized word that is a sentence starter, not part of a place.
_CLAUSE_WORDS = {
    "i", "i'm", "we", "you", "can", "could", "would", "will", "please",
    "and", "but", "so", "then", "also", "find", "get", "show", "tell",
    "what", "how", "where", "who", "which", "is", "are", "do", "does",
    "the", "a", "an", "in", "on", "at", "for", "with", "from", "to", "of",
    "if", "that", "this", "it", "they", "there", "here", "using", "use",
    "return", "give", "calculate", "compute",
}


def _trim_clause_tail(value):
    """Drop sentence machinery a capitalized run swallowed at its end."""
    words = str(value or "").split()
    while len(words) > 1 and words[-1].lower().strip(",.") in _CLAUSE_WORDS:
        words.pop()
    return " ".join(words).strip(" ,")


def _trim_clause_head(value):
    words = str(value or "").split()
    while len(words) > 1 and words[0].lower().strip(",.") in _CLAUSE_WORDS:
        words.pop(0)
    return " ".join(words)


def address_spans(text):
    """Street addresses: "2020 Addison Street, Berkeley, CA, USA"."""
    out = []
    pat = re.compile(
        r"\b\d{1,5}[A-Za-z]?\s+[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,4}\s+"
        r"(?:%s)\b" % _STREET_WORDS, re.I)
    for m in pat.finditer(text):
        end = m.end()
        # the comma tail is the rest of the same address, one short
        # capitalized part at a time; an ordinary clause word ends it.
        while True:
            tail = re.match(r",\s*([A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,2})",
                            text[end:])
            if not tail:
                break
            part = tail.group(1)
            if part.split()[0].lower() in _CLAUSE_WORDS:
                break
            end += tail.end()
        value = text[m.start():end].strip(" ,")
        if len(value.split()) >= 3:
            out.append(("address", value, m.start(), end, 5.0))
    return out


def comma_place_spans(text):
    """Generic ``City, Region`` places: "London, UK", "Paris, France".

    The city/state reader in the extraction module knows US states; a live
    API's location is often a city with a country or a foreign region code
    ("Riga, Latvia", "Divinópolis, MG").  The shape is the same - a
    capitalized name, a comma, a short capitalized region - so the rule is
    the shape, not the country list.
    """
    out = []
    pat = re.compile(
        r"\b([A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3})\s*,\s*"
        r"((?:[A-Z]{2,3}\.?|[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,2})"
        r"(?![A-Za-z]))")
    for m in pat.finditer(text):
        city = _trim_clause_tail(_trim_clause_head(m.group(1)))
        region = _trim_clause_tail(_trim_clause_head(m.group(2)))
        if not city or not region:
            continue
        if city.split()[0].lower() in _MONTH_WORDS:
            continue  # "December 13, 2019" is a date
        if city.lower() in _CLAUSE_WORDS or region.lower() in _CLAUSE_WORDS:
            continue
        value = "%s, %s" % (city, region)
        start = text.find(city, m.start(1), m.start(2))
        out.append(("place", value, start, start + len(value), 3.0))
    return out


_MONTH_WORDS = {"january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november",
                "december"}


def month_spans(text):
    """Bare month names as a typed span (a ``month`` field wants "December")."""
    return [("month", m.group(0), m.start(), m.end(), 2.0)
            for m in re.finditer(
                r"\b(?:%s)\b" % "|".join(sorted(_MONTH_WORDS, key=len,
                                               reverse=True)),
                text, re.I)]


def _literal_tokens(text):
    """(value, start, end) for bracketed lists and brace dicts, parsed."""
    out = []
    for m in re.finditer(r"\[[^\[\]\n]{1,200}\]|\{[^{}\n]{1,200}\}", text):
        raw = m.group(0)
        parsed = None
        try:
            parsed = json.loads(raw)
        except ValueError:
            try:
                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                parsed = None
        if parsed is None:
            # a dict written without quotes around its keys: {a: 1, b: 2}
            body = raw[1:-1]
            pairs = re.findall(
                r"([A-Za-z_][\w ]*?)\s*:\s*([^,{}]+)", body)
            if len(pairs) >= 2 and raw.startswith("{"):
                parsed = {k.strip(): _coerce_scalar(v) for k, v in pairs}
        if isinstance(parsed, (list, dict)) and parsed:
            out.append((parsed, m.start(), m.end()))
    return out


def _coerce_scalar(raw):
    v = str(raw).strip().strip("'\"")
    num = number_value(v)
    return num if num is not None else v


def literal_spans(text):
    """JSON/Python literals in the query as one structured span."""
    return [("literal", v, s, e, 3.0 + min(len(str(v)), 20) / 20.0)
            for v, s, e in _literal_tokens(text)]


def percent_spans(text):
    """Percentages: the figure and, for fraction fields, the fraction."""
    out = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text):
        num = float(m.group(1))
        out.append(("percent", num / 100.0, m.start(1), m.end(), 3.0))
    return out


def money_spans(text):
    """Money with a magnitude suffix: "$1.2M" is 1200000, not 1.2."""
    out = []
    pat = re.compile(
        r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB](?![A-Za-z]))?")
    for m in pat.finditer(text):
        val = _scaled_number(m.group(1), m.group(2))
        if val is not None:
            out.append(("money", val, m.start(), m.end(), 3.0))
    # a stated loss is a negative amount: the argument's name ("gain_loss")
    # is about the signed quantity, and the sign is in the sentence.
    for m in re.finditer(
            r"\b(?:loss|deficit|debt|expense)s?\s+of\s+\$?\s*"
            r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB](?![A-Za-z]))?",
            text, re.I):
        val = _scaled_number(m.group(1), m.group(2))
        if val is not None:
            out.append(("money", -abs(val), m.start(), m.end(), 3.5))
    for m in re.finditer(
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB](?![A-Za-z]))?"
            r"\s+(?:in\s+)?(?:loss|losses|deficit)",
            text, re.I):
        val = _scaled_number(m.group(1), m.group(2))
        if val is not None:
            out.append(("money", -abs(val), m.start(), m.end(), 3.5))
    return out


def attribute_spans(text):
    """A value stated by its role: "black as their special request".

    The role phrase after "as" is the argument the value belongs to, so the
    span carries it as its key - the same contract a ``key=value`` pair has.
    """
    out = []
    for m in re.finditer(
            r"\b(?:with|has|have|having|who has|that has|is|are)\s+"
            r"([A-Za-z][\w -]{0,30}?)\s+as\s+"
            r"(?:their|the|its|a|an|my|your|our)\s+([\w ]{1,30})", text,
            re.I):
        value = m.group(1).strip()
        role = m.group(2).strip()
        if value and value.lower() not in _CLAUSE_WORDS:
            out.append(("attribute", value, m.start(1), m.end(1), 2.5,
                        {"key": role}))
    return out


def format_spans(text):
    """The output shape a request asks for: "in the form of dictionary"."""
    out = []
    for m in re.finditer(
            r"\b(?:in the form of|as (?:a|an)|return(?:ed)? as|output as"
            r"|format(?:ted)? as|represented as)\s+"
            r"([A-Za-z][\w -]{1,30})", text, re.I):
        value = _trim_clause_tail(m.group(1).strip())
        if value:
            out.append(("format", value.lower(), m.start(1), m.end(1), 3.0))
    return out


def joined_enumeration_spans(text):
    """Comma/and enumerations joined into one string: "A, B".

    Some arguments are a single string that carries several values
    ("repos": "org/one,org/two").  The list reader already yields the items
    as a list; this yields the joined spelling too, so a string field can
    take the whole enumeration instead of one member of it.
    """
    out = []
    stop = {"and", "or", "&", "with", "in", "on", "at", "for", "to", "of",
            "the", "a", "an", "by", "from", "as", "can", "could", "would",
            "will", "i", "we", "you", "please", "find", "get", "show",
            "tell", "what", "how", "where", "who", "which"}
    for m in re.finditer(
            r"([A-Za-z][\w./-]*(?:/[A-Za-z][\w.-]*)?)"
            r"(?:\s*(?:,|and|&)\s*([A-Za-z][\w./-]*(?:/[A-Za-z][\w.-]*)?))+",
            text):
        parts = re.findall(
            r"[A-Za-z][\w./-]*(?:/[A-Za-z][\w.-]*)?", m.group(0))
        parts = [p for p in parts if p.lower() not in ("and", "or", "&")]
        while parts and parts[-1].lower() in stop:
            parts.pop()
        while parts and parts[0].lower() in stop:
            parts.pop(0)
        if len(parts) < 2 or len(set(parts)) < 2:
            continue
        # only an identifier-shaped enumeration: a plain "New York, NY" is a
        # place, not a list argument.
        if not any("/" in p or "_" in p or re.search(r"[a-z][A-Z]", p)
                   for p in parts):
            continue
        start = text.find(parts[0], m.start())
        end = text.find(parts[-1], start) + len(parts[-1])
        out.append(("joined", ",".join(parts), start, end, 2.0 + len(parts)))
    return out


#: Readers this organ adds to the extraction module's reader set.
EXTRA_READERS = (address_spans, comma_place_spans, month_spans,
                 literal_spans, percent_spans, money_spans, format_spans,
                 joined_enumeration_spans, attribute_spans)


# ---------------------------------------------------------------------------
# value affinity
# ---------------------------------------------------------------------------

def value_units(value):
    """Unit families a value states: "600 seconds" -> {'time'}."""
    fam = set()
    for w in re.findall(r"[A-Za-z%µ°]+", str(value or "")):
        f = unit_family(w)
        if f:
            fam.add(f)
    if str(value or "").strip().endswith("%"):
        fam.add("percent")
    return fam


def _value_kind_like(value):
    """A coarse kind for an already-bound value, for affinity scoring."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, (list, dict)):
        return "literal"
    s = str(value or "")
    if re.search(r"\d", s):
        return "number"
    return "value"


def affinity(field, base, anchor, meta, cand, tags=None):
    """0..1 evidence that ``cand`` is what ``field`` asks for.

    This is the field-specific part of ranking: a time argument takes the
    figure whose unit is seconds, not the one next to it; a location takes a
    place, not a unit word; a fraction field takes "95%" as 0.95.
    """
    tags = tags or set()
    value = cand.get("value")
    kind = cand.get("kind") or ""
    unit = cand.get("unit") or ""
    fam = field_family(field, anchor)
    got = unit_family(unit) if unit else None
    if got is None and isinstance(value, str):
        units = value_units(value)
        got = next(iter(units)) if len(units) == 1 else None
    want = fam
    if want == "time" and cand.get("clock"):
        # "5 pm" is a time even though it carries no unit word.
        return 1.0
    if want and got:
        if want == got:
            return 1.0
        if {want, got} <= {"length", "speed"} or {want, got} <= {"percent",
                                                               "money"}:
            return 0.6
        return 0.0
    if "place" in tags:
        if kind in ("place", "place_city", "place_state", "address"):
            conf = min(1.0, float(cand.get("score") or 0.0) / 3.0)
            return 0.5 + 0.5 * conf
        if kind in ("unit", "temporal", "month", "number", "percent") \
                or re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?",
                                str(value).strip()):
            # a figure is not a place, whatever span shape it came in
            # ("67813" is also a quoted code span).
            return 0.0
    if kind in ("place", "address") and want in (None, "length"):
        if "place" in tags:
            return 1.0 if want != "length" else 0.4
        if not tags:
            return 0.5
        return 0.2
    if not measure_system(meta) and ("unit" in tags
                               or str(field).lower().endswith("_unit")
                               or str(field).lower() == "unit"):
        if kind == "unit":
            return 0.9 if cand.get("for_number") is not None else 0.5
        if isinstance(value, str) and unit_family(value):
            return 0.8
        if isinstance(value, str) and re.match(r"^\d", value):
            return 0.0
    if kind == "percent":
        return 1.0 if wants_fraction(field, anchor) else 0.4
    if wants_fraction(field, anchor) and kind == "number":
        return 0.5
    declared = str((meta or {}).get("type") or "").lower()
    if declared in ("array", "list", "tuple") and isinstance(value, list):
        return 1.0
    if declared in ("object", "dict") and isinstance(value, dict):
        return 1.0
    date_field = base == "date" or "date" in str(field).lower()
    if date_field:
        if kind in ("date", "temporal") and re.search(r"\d", str(value)):
            return 1.0
        if kind in ("month", "temporal"):
            return 0.2
    if kind in ("temporal", "month") and "temporal" in tags:
        return 1.0
    if kind == "month" and "month" in str(field).lower():
        return 1.0
    if kind == "format" and "type" in tags:
        return 0.8
    if kind == "attribute":
        key = set(re.findall(r"[a-z]+",
                             str(cand.get("key") or "").lower()))
        own = set(re.findall(r"[a-z]+",
                             (str(field) + " " + str(anchor)).lower()))
        return 1.0 if key and key & own else 0.2
    if kind == "joined":
        return 0.7
    if kind == "literal":
        return 0.8
    return 0.3


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------

def _strip_number_prefix(value):
    m = re.match(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*([A-Za-z%°µ]+.*)$", str(value))
    return m.group(1).strip() if m else value


def normalize_value(field, value, base, anchor="", meta=None):
    """The value as the argument's declared type: 10cm -> 10 for a number,
    "10cm" -> "cm" for a unit, 95% -> 0.95 for a fraction."""
    meta = meta or {}
    declared = str(meta.get("type") or "").lower()
    if base == "number" or declared in ("integer", "number", "float"):
        num = number_value(value)
        if num is None:
            # a figure written with its unit is still the number: the unit
            # belongs to the sentence, not to the argument.
            m = _NUMBER_RE.match(str(value).strip())
            if m and m.end() < len(str(value).strip()):
                num = number_value(m.group(0))
        if num is not None:
            if wants_fraction(field, anchor) and \
                    str(value).strip().endswith("%"):
                return num / 100.0
            return num
        frac = str(value).strip()
        if frac.endswith("%"):
            num = number_value(frac[:-1])
            if num is not None:
                return num / 100.0 if wants_fraction(field, anchor) else num
        return value
    if base == "boolean" or declared == "boolean":
        if isinstance(value, bool):
            return value
        low = str(value).strip().lower()
        if low in ("true", "yes", "on"):
            return True
        if low in ("false", "no", "off"):
            return False
        return value
    if str(field).lower().endswith("unit") or str(field).lower() == "unit":
        return _strip_number_prefix(value)
    if declared in ("array", "list", "tuple"):
        items = meta.get("items") or {}
        if isinstance(value, list):
            if str(items.get("type")).lower() in ("array", "list") \
                    and value and not isinstance(value[0], (list, dict)):
                # the schema says array of arrays and the sentence stated a
                # flat run: one inner array is the declared shape.
                return [value]
            return value
        parsed = _parse_literal(value)
        if isinstance(parsed, list):
            return parsed
        return value
    if declared in ("object", "dict"):
        if isinstance(value, dict):
            return value
        parsed = _parse_literal(value)
        if isinstance(parsed, dict):
            return parsed
        return value
    return value


def _parse_literal(value):
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except ValueError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None


# ---------------------------------------------------------------------------
# the binder
# ---------------------------------------------------------------------------

def _key(c):
    return (str(c.get("value", "")).lower(), c.get("start"), c.get("end"))


def _tkey(value):
    """Identity of a value across surfaces: case and trailing punctuation."""
    return re.sub(r"\W+$", "", str(value).strip().lower())


def _date_field(field, base_of):
    return (base_of or {}).get(field) == "date" or "date" in str(field).lower()


def _looks_like_date(value):
    """Whether a value already names a date (ISO, slash, month-day-year)."""
    s = str(value or "").strip()
    if not s or not re.search(r"\d", s):
        return False
    if re.search(r"\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{1,4})?", s):
        return True
    return bool(re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov"
                          r"|dec)[a-z]*\b", s, re.I))


def _extends(current, best):
    """True when the existing value already contains the candidate.

    "Tel Aviv, Israel" extends "Tel Aviv": the shorter span is not better
    evidence, it is a piece of what is already stored.  Only strings are
    compared this way - 10 is not a better reading of 100.
    """
    if not isinstance(current, str):
        return False
    cur = current.strip().lower()
    val = str(best.get("value") or "").strip().lower()
    if not cur or not val or cur == val:
        return False
    return val in cur


def bind_fields(candidates, fields, accept, required=(), existing=None,
                anchor_ok=None, compatible=None, strong=None,
                strong_correct=None, affinity_fn=None,
                base_of=None, anchor_of=None, meta_of=None, tags_of=None,
                min_score=1.0, optional_min=2.0,
                optional_requires_evidence=True, correct=True,
                prune_optional=False, grounded=None):
    """Bind typed spans to declared fields, reconciling an existing call.

    Filling follows the original contract: a field takes only an accepted
    kind, a required field uses ``min_score``, an optional one needs its
    anchor beside the span or a self-evident span.  On top of that:

    * an existing value is *corrected* when the sentence has a span that is
      clearly better evidence than the value (a place for a location that
      currently holds a unit word, the source spelling of a name, a figure
      whose unit matches the field while the current one does not);
    * an existing value is *normalized* to the declared type (10cm -> 10,
      "10cm" -> "cm", 95% -> 0.95);
    * optionally, an unmentioned optional argument with no supporting span
      is pruned rather than left as an invented value.

    Returns ``{"bindings": {field: cand}, "corrections": [...],
    "pruned": [...], "abstained": [...]}``.
    """
    required = {str(f) for f in required or ()}
    existing = existing if existing is not None else {}
    base_of = base_of or {}
    anchor_of = anchor_of or {}
    meta_of = meta_of or {}
    tags_of = tags_of or {}
    cands = [dict(c) for c in candidates or ()]
    used = set()
    bindings, corrections, pruned, abstained = {}, [], [], []
    # every value the partial call already states is spoken for: another
    # field's value is not a rival reading of this one, and a field that
    # repeats another field's value is the one that is probably wrong.
    taken = {}
    held = {f: v for f, v in existing.items() if v is not None}
    for f in fields or ():
        v = held.get(f)
        if v is not None:
            taken.setdefault(_tkey(v), set()).add(f)

    def aff(field, cand):
        if affinity_fn is not None:
            return float(affinity_fn(field, cand) or 0.0)
        return affinity(field, base_of.get(field, "value"),
                        anchor_of.get(field, ""), meta_of.get(field) or {},
                        cand, tags_of.get(field) or set())

    def probe(value):
        """A stored value as a candidate, with the unit its span carries.

        An existing value is bare ("20"), but the sentence may state it with
        a unit ("20 kg"): the unit is part of what the value means.
        """
        same = [c for c in cands
                if str(c.get("value")).strip().lower()
                == str(value).strip().lower()]
        if same:
            # the sentence already typed this value ("Los Angeles" is a
            # place): the stored value inherits that kind and unit.
            p = dict(max(same, key=lambda c: float(c.get("score") or 0.0)))
            p["value"] = value
        else:
            p = {"kind": _value_kind_like(value), "value": value}
        return p

    def existing_aff(field, value):
        if _date_field(field, base_of) and _looks_like_date(value):
            # "01-01-2021" is a date even when the sentence words it
            # differently: the argument's meaning is satisfied.
            return 1.0
        a = aff(field, probe(value))
        holders = taken.get(_tkey(value), set()) - {field}
        if holders:
            # the same value in two arguments: one of them is a copy.  The
            # first argument keeps it (the sentence states values in order),
            # the later one is the copy that must find its own span.
            order = {f: i for i, f in enumerate(fields or ())}
            if field in order and any(order.get(f, 1 << 30) < order[field]
                                     for f in holders):
                return min(a, 0.1)
        return a

    def anchor_bonus(field, cand):
        return float(anchor_ok(field, cand) or 0.0) if anchor_ok else 0.0

    def blocked(value):
        """Whether another argument's value may be taken over.

        Only a mutual exchange qualifies: every holder must be at least as
        happy with this field's current value as with the one it holds.
        Swapped figures ("440Hz ... 5 seconds" bound as frequency=5,
        duration=440) qualify; an arbitrary second number does not.
        """
        holders = taken.get(_tkey(value), set()) - {field}
        if not holders:
            return False
        current = held.get(field)
        if current is None:
            return True
        for other in holders:
            if aff(other, probe(current)) < 0.8:
                return True
        return False

    def span_of(value):
        """The span the sentence gives a stored value, or None."""
        if value is None:
            return None
        p = probe(value)
        s, e = p.get("start"), p.get("end")
        if isinstance(s, int) and isinstance(e, int) and e > s:
            return (s, e)
        return None

    def proximity(cand):
        """How close a span is to the values this call already states.

        A parallel request states each sub-call in one place: the city next
        to its purchase amount, the weight next to its height.  Distance is
        evidence, not proof, so it only breaks near-ties.
        """
        cs, ce = cand.get("start"), cand.get("end")
        if not isinstance(cs, int) or not isinstance(ce, int):
            return 0.0
        best = 0.0
        for other in fields or ():
            if other == field:
                continue
            sp = span_of(held.get(other))
            if not sp:
                continue
            s, e = sp
            d = 0 if not (ce < s or e < cs) else min(abs(cs - e), abs(s - ce))
            best = max(best, 1.0 / (1.0 + d / 20.0))
        return best

    def prune_worthy(field, current):
        """Whether an existing optional figure is an invention to drop.

        A bare number bound to an optional argument the request never names
        is the easiest argument to invent ("between two charges" filling a
        permittivity).  The sentence has to name the argument or its anchor,
        or declare the value in an enum, for the value to stay.
        """
        if not prune_optional or field in required or current is None:
            return False
        if (meta_of.get(field) or {}).get("enum"):
            return False
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            return False
        if anchor_ok is not None and anchor_ok(
                field, {"start": 0, "end": 0, "value": current}):
            return False
        if any(str(c.get("value")) == str(current) for c in cands):
            # a typed span states this figure: it is grounded even when the
            # argument's own name is not repeated.
            return False
        if grounded is not None and grounded(current):
            return False
        return True

    for field in fields or ():
        kinds = list(accept.get(field) or ())
        if not kinds:
            continue
        pool = [c for c in cands if c.get("kind") in kinds
                and _key(c) not in used
                and not blocked(c.get("value"))
                and (compatible is None or compatible(field, c))]
        current = existing.get(field)
        if current is not None and pool:
            # A candidate nobody else holds and that fits this field is
            # preferred over one that would have to be taken from another
            # argument: 6cm and 10cm are base and height in the order the
            # sentence says them, not whichever unit matches first.
            free = [c for c in pool
                    if not (taken.get(str(c.get("value")).strip().lower(),
                                      set()) - {field})
                    and aff(field, c) >= 0.8]
            if free:
                pool = free
        if not pool:
            if prune_worthy(field, current):
                pruned.append({"field": field, "value": current,
                               "reason": "unmentioned_optional"})
            else:
                abstained.append({"field": field,
                                  "reason": "no_typed_candidate",
                                  "required": field in required})
            continue

        def rank(c):
            bonus = anchor_bonus(field, c)
            a = aff(field, c)
            return (kinds.index(c["kind"]) if c["kind"] in kinds else 99,
                    -(float(c.get("score") or 0.0) + bonus + 4.0 * a
                      + 6.0 * proximity(c)),
                    c.get("start") or 0, c.get("end") or 0)

        pool.sort(key=rank)
        best = pool[0]
        if current is not None:
            if ("unit" in (tags_of.get(field) or set())
                    or str(field).lower().endswith("_unit")
                    or str(field).lower() == "unit") \
                    and value_units(current):
                # "km/h" is a unit even though it is not one lexicon word:
                # a stated unit is not replaced by a neighbouring one.
                continue
            best_a = aff(field, best)
            cur_a = existing_aff(field, current)
            same_value = (str(current).strip()
                          == str(best.get("value")).strip())
            same_spelling = (isinstance(current, str)
                             and isinstance(best.get("value"), str)
                             and current.strip().lower()
                             == best["value"].strip().lower()
                             and current != best["value"])
            unit_evidence = (base_of.get(field) == "number"
                             and best_a >= 0.9 and cur_a < 0.5
                             and any(str(c.get("value")) == str(current)
                                     for c in cands))
            percent_evidence = (
                best.get("kind") == "percent"
                and wants_fraction(field, anchor_of.get(field, "")))
            strict = strong_correct if strong_correct is not None else strong
            strong_evidence = bool(
                strict is not None and strict(best)
                and not _extends(current, best)
                and not any(strict(c) for c in cands
                            if str(c.get("value")).strip().lower()
                            == str(current).strip().lower()))
            cur_span = span_of(current)
            prox_best = proximity(best)
            prox_cur = proximity({"start": cur_span[0], "end": cur_span[1]}) \
                if cur_span else 0.0
            prox_evidence = (cur_span is not None
                             and prox_best - prox_cur >= 0.2
                             and aff(field, best) >= 0.6
                             and (existing_aff(field, current) < 0.8
                                  or prox_best - prox_cur >= 0.4))
            cur_grounded = any(str(c.get("value")) == str(current)
                               for c in cands)
            margin_ok = (best_a - cur_a >= 0.6
                         and not _extends(current, best)
                         and (cur_grounded
                              or base_of.get(field) != "number"))
            if correct and not same_value and (
                    same_spelling or margin_ok or prox_evidence or
                    unit_evidence or percent_evidence or strong_evidence):
                why = ("source_spelling" if same_spelling else
                       "unit_match" if unit_evidence else
                       "proximity" if prox_evidence else
                       "percent_match" if percent_evidence else
                       "strong_span" if strong_evidence else
                       "typed_evidence")
                corrections.append({"field": field, "from": current,
                                     "to": best.get("value"), "why": why,
                                     "kind": best.get("kind")})
                bindings[field] = best
                used.add(_key(best))
                held[field] = best.get("value")
                taken.get(_tkey(current), set()).discard(field)
                taken.setdefault(_tkey(best.get("value")), set()).add(field)
            else:
                if prune_worthy(field, current):
                    pruned.append({"field": field, "value": current,
                                   "reason": "unmentioned_optional"})
                elif aff(field, best) >= 0.5 or (strong is not None
                                                 and strong(best)):
                    abstained.append({"field": field,
                                      "reason": "kept_existing",
                                      "required": field in required,
                                      "kind": best.get("kind"),
                                      "rejected": best.get("value")})
            continue

        threshold = min_score
        if field not in required \
                and not anchor_bonus(field, best) \
                and not (strong is not None and strong(best)) \
                and aff(field, best) < 0.7:
            threshold = (float("inf") if optional_requires_evidence
                         else optional_min)
        if float(best.get("score") or 0.0) < threshold:
            abstained.append({"field": field, "reason": "low_confidence",
                              "required": field in required,
                              "kind": best.get("kind"),
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        bindings[field] = best
        used.add(_key(best))
        held[field] = best.get("value")
        taken.setdefault(_tkey(best.get("value")), set()).add(field)

    # a value that is already right in meaning but wrong in surface is
    # normalized even when no span competes with it.
    for field in fields or ():
        if field in bindings or field not in existing:
            continue
        base = base_of.get(field, "value")
        meta = meta_of.get(field) or {}
        norm = normalize_value(field, existing[field], base,
                               anchor_of.get(field, ""), meta)
        if norm != existing[field]:
            corrections.append({"field": field, "from": existing[field],
                                 "to": norm, "why": "normalized"})
            bindings[field] = {"kind": "normalized", "value": norm,
                               "start": 0, "end": 0, "score": 0.0}
    # and a bound candidate is normalized to the argument's declared type:
    # "10cm" is 10 for an integer, "10cm" is "cm" for a unit.
    for field, cand in list(bindings.items()):
        base = base_of.get(field, "value")
        meta = meta_of.get(field) or {}
        norm = normalize_value(field, cand.get("value"), base,
                               anchor_of.get(field, ""), meta)
        if norm != cand.get("value"):
            corrections.append({"field": field, "from": cand.get("value"),
                                 "to": norm, "why": "normalized"})
            fixed = dict(cand)
            fixed["value"] = norm
            bindings[field] = fixed
    return {"bindings": bindings, "corrections": corrections,
            "pruned": pruned, "abstained": abstained}


def bind_arguments(query, fields, parameters, partial=None, anchor_ok=None,
                   tags_of=None):
    """Bind a query's spans to a tool's declared parameters.

    ``fields`` is the registry field map (``{"name": "base@anchor"}``),
    ``parameters`` the tool's JSON Schema, ``partial`` the arguments already
    planned.  This is the self-contained entry point an external harness can
    call; it reads spans with the extraction module and applies the same
    policy as the in-pipeline pass.
    """
    from core_py import extraction_bind as _eb

    t = {"fields": fields, "parameters": parameters,
         "field_meta": {}, "verbs": {"create": ["use"]}}
    out = dict(partial or {})
    _eb.bind_typed(_NullEngine(), t, out, query)
    return {k: v for k, v in out.items() if not k.startswith("_")}


class _NullEngine:
    """The binder's anchor evidence is optional; this engine has none."""

    _anchor_evidence = None
