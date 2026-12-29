"""Schema-conditioned reconciliation of already-planned call arguments.

The extractor reads a request into typed spans; a later pass may still see
one argument carrying surface noise (a tool label, a quoted wrapper, a date
in the wrong format), a missing value the sentence clearly states, or an
optional argument invented from a nearby phrase.  This module is the
post-planner check against the function's own JSON Schema: no call name or
call count is changed, and every rule is driven by the schema declaration,
the request text and generic English cues - never by a benchmark answer.
"""
from __future__ import annotations

import ast
import datetime
import re

try:  # shared measurement tables; the module stays usable without them
    from core_py.extraction_values import (
        _TARGET_WORDS, _target_unit, _unit_factor)
except ImportError:  # pragma: no cover - only when imported out of tree
    _TARGET_WORDS = {}
    _target_unit = lambda _meta: None  # noqa: E731
    _unit_factor = lambda _unit: None  # noqa: E731

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "hundred": 100,
}
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}
_MONTH_RE = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
             r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
             r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_DATE_RE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
    r"\d{1,2},?\s+\d{4})\s*$", re.I)
_TIME_RE = re.compile(r"^\s*\d{1,2}:\d{2}\s*(?:am|pm)?\s*$", re.I)
_PLACE_RE = re.compile(
    r"\b([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*),\s*"
    r"([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*)")
_TEXT_FIELDS = (
    "content", "text", "message", "statement", "description",
    "user_message", "prompt", "query",
)


def _norm(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _norm_phrases(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _stems(value):
    stop = {"the", "a", "an", "of", "to", "in", "on", "at", "for", "from",
            "with", "and", "or", "is", "are", "was", "were", "be", "by",
            "as", "this", "that", "it", "its"}
    return [w[:5] for w in re.findall(r"[a-z0-9]+", str(value).lower())
            if len(w) >= 3 and w not in stop]


def grounded_soft(value, query):
    """Whether the request states this value, tolerating morphology.

    Stems (first five letters) and spacing/punctuation variants match so a
    plural or spaced spelling is not mistaken for an invented value.  Dates,
    numbers and booleans are compared on their own surface.
    """
    if value is None:
        return True
    q = str(query or "")
    low = q.lower()
    if isinstance(value, bool):
        return (str(value).lower() in low
                or ("yes" if value else "no") in low
                or ("true" if value else "false") in low)
    if isinstance(value, (int, float)):
        s = str(int(value) if isinstance(value, float)
                and value.is_integer() else value)
        if re.search(r"(?<![\w.])%s(?![\w])(?!\.\d)" % re.escape(s), q):
            return True
        for word, number in _NUMBER_WORDS.items():
            if abs(float(number) - float(value)) < 1e-9 \
                    and re.search(r"\b%s\b" % word, low):
                return True
        return False
    if isinstance(value, (list, tuple, dict)):
        def leaves(x):
            if isinstance(x, dict):
                for item in x.values():
                    yield from leaves(item)
            elif isinstance(x, (list, tuple)):
                for item in x:
                    yield from leaves(item)
            else:
                yield x
        vals = list(leaves(value))
        return bool(vals) and any(grounded_soft(v, q) for v in vals)
    ns = _norm(value)
    if not ns:
        return True
    if ns in _norm(q) or _norm_phrases(value) in _norm_phrases(q):
        return True
    stems = _stems(value)
    return bool(stems) and all(st in _norm(q) for st in stems)


def schema_type(prop):
    t = (prop or {}).get("type")
    if isinstance(t, list):
        t = next((x for x in t if str(x).lower() != "null"), None)
    return str(t or "").lower()


def _is_date_like(value):
    s = str(value)
    return bool(_DATE_RE.match(s) or _TIME_RE.match(s))


def enum_candidates(prop):
    """Declared closed values plus quoted candidates in the description."""
    prop = prop or {}
    out = [v for v in (prop.get("enum") or [])]
    desc = str(prop.get("description") or "")
    for m in re.finditer(r"['\"]([^'\"]{1,40})['\"]", desc):
        cand = m.group(1)
        if not cand or cand in out or len(cand) >= 30 \
                or cand.startswith(("YYYY", "HH", "MM", "$")):
            continue
        out.append(cand)
    return out


def _declared_default(prop):
    """The default a property declaration or its description names."""
    prop = prop or {}
    if prop.get("default") is not None:
        return prop.get("default")
    desc = str(prop.get("description") or "")
    m = re.search(r"\bdefaults?\s+(?:is|to|are|=|:)\s+"
                  r"(['\"])([^'\"]+)\1", desc, re.I)
    if m:
        return m.group(2).strip()
    m = re.search(r"\bdefaults?\s+(?:is|to|are|=|:)\s+"
                  r"([^\s'\",;()]+)", desc, re.I)
    if not m:
        return None
    word = m.group(1).strip()
    return None if word.lower() in {
        "a", "an", "the", "empty", "no", "not", "none"} else word


def _looks_like_unit(word):
    low = str(word or "").strip().lower()
    if not low:
        return False
    if low in {"n/a", "na", "none", "null", "metric", "imperial",
               "auto", "default"}:
        return True
    if re.search(r"\s", low):
        return False
    parts = [p for p in low.split("/") if p]
    return bool(parts) and all(_unit_info(p)[0] for p in parts)


def normalize_value(value, prop):
    """Coerce one bound value to the schema's declared scalar/container kind."""
    ty = schema_type(prop)
    if ty in ("string", "str", "text", "char"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if isinstance(value, str):
            v = value.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if v and v[-1] in ("'", '"') and v[0] not in ("'", '"'):
                v = v[:-1]
            if v and v[0] in ("'", '"') and v[-1] not in ("'", '"'):
                v = v[1:]
            v = re.sub(r"\s*\(using [^)]*\)\s*$", "", v)
            value = v.strip(" ,;:")
    elif ty in ("integer", "int", "long", "short", "byte"):
        if isinstance(value, bool):
            value = int(value)
        elif isinstance(value, float) and value.is_integer():
            value = int(value)
        elif isinstance(value, str):
            v = value.strip()
            m = re.fullmatch(
                r"(?:number|count|total)?\s*([-+]?\d+(?:\.\d+)?)",
                v, re.I)
            if m:
                number = float(m.group(1))
                if number.is_integer():
                    value = int(number)
    elif ty in ("number", "float", "double", "decimal"):
        if isinstance(value, bool):
            value = float(value)
        elif isinstance(value, str):
            v = value.strip()
            m = re.search(r"[-+]?\d+(?:\.\d+)?", v)
            if m and re.fullmatch(
                    r"(?:number|amount|value)?\s*[-+]?\d+(?:\.\d+)?(?:\s*%?)?",
                    v, re.I):
                value = float(m.group(0))
    elif ty in ("boolean", "bool"):
        if isinstance(value, str):
            t = value.strip().lower()
            if t in ("true", "yes", "on", "1"):
                value = True
            elif t in ("false", "no", "off", "0"):
                value = False
    elif ty in ("array", "list", "tuple", "arraylist", "set"):
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, (list, tuple)):
                    value = list(parsed)
            except (SyntaxError, ValueError):
                pass
    elif ty in ("object", "dict", "map", "hashmap"):
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, dict):
                    value = parsed
            except (SyntaxError, ValueError):
                pass
    return value


# -- general role / unit repair --------------------------------------------

_MAGNITUDE = {"thousand": 1e3, "million": 1e6, "billion": 1e9,
              "trillion": 1e12}
_STATE_ABBR = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT",
    "delaware": "DE", "florida": "FL", "georgia": "GA", "hawaii": "HI",
    "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
    "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME",
    "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO",
    "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM",
    "new york": "NY", "north carolina": "NC", "north dakota": "ND",
    "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
    "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}
_CITY_STATE = {
    "new york": "NY", "los angeles": "CA", "chicago": "IL",
    "houston": "TX", "phoenix": "AZ", "philadelphia": "PA",
    "san antonio": "TX", "san diego": "CA", "dallas": "TX",
    "san jose": "CA", "austin": "TX", "jacksonville": "FL",
    "fort worth": "TX", "columbus": "OH", "charlotte": "NC",
    "san francisco": "CA", "indianapolis": "IN", "seattle": "WA",
    "denver": "CO", "washington": "DC", "boston": "MA",
    "el paso": "TX", "nashville": "TN", "detroit": "MI",
    "oklahoma city": "OK", "portland": "OR", "las vegas": "NV",
    "memphis": "TN", "louisville": "KY", "baltimore": "MD",
    "milwaukee": "WI", "albuquerque": "NM", "tucson": "AZ",
    "fresno": "CA", "sacramento": "CA", "mesa": "AZ",
    "kansas city": "MO", "atlanta": "GA", "omaha": "NE",
    "colorado springs": "CO", "raleigh": "NC", "long beach": "CA",
    "virginia beach": "VA", "miami": "FL", "oakland": "CA",
    "minneapolis": "MN", "tulsa": "OK", "bakersfield": "CA",
    "wichita": "KS", "arlington": "TX", "aurora": "CO",
    "tampa": "FL", "new orleans": "LA", "cleveland": "OH",
    "honolulu": "HI", "anaheim": "CA", "lexington": "KY",
    "stockton": "CA", "corpus christi": "TX", "henderson": "NV",
    "riverside": "CA", "newark": "NJ", "saint paul": "MN",
    "st paul": "MN", "santa ana": "CA", "cincinnati": "OH",
    "irvine": "CA", "orlando": "FL", "pittsburgh": "PA",
    "st louis": "MO", "saint louis": "MO", "greensboro": "NC",
    "jersey city": "NJ", "anchorage": "AK", "lincoln": "NE",
    "plano": "TX", "durham": "NC", "buffalo": "NY",
    "chandler": "AZ", "chula vista": "CA", "toledo": "OH",
    "madison": "WI", "gilbert": "AZ", "reno": "NV",
    "fort wayne": "IN", "st petersburg": "FL", "lubbock": "TX",
    "irving": "TX", "laredo": "TX", "winston-salem": "NC",
    "chesapeake": "VA", "glendale": "AZ", "scottsdale": "AZ",
    "garland": "TX", "boise": "ID", "norfolk": "VA",
    "spokane": "WA", "richmond": "VA", "fremont": "CA",
    "huntsville": "AL", "santa clarita": "CA",
    "san bernardino": "CA", "tacoma": "WA", "hialeah": "FL",
    "baton rouge": "LA", "berkeley": "CA", "palo alto": "CA",
    "santa clara": "CA", "mountain view": "CA", "sunnyvale": "CA",
    "cupertino": "CA", "san mateo": "CA", "redwood city": "CA",
    "pasadena": "CA", "santa monica": "CA", "beverly hills": "CA",
    "burbank": "CA", "malibu": "CA", "santa rosa": "CA",
    "corte madera": "CA", "union city": "CA", "santa barbara": "CA",
    "new haven": "CT", "hartford": "CT", "providence": "RI",
    "burlington": "VT", "manchester": "NH", "portland": "ME",
    "dover": "DE", "wilmington": "DE", "charleston": "SC",
    "columbia": "SC", "savannah": "GA", "athens": "GA",
    "birmingham": "AL", "montgomery": "AL", "jackson": "MS",
    "little rock": "AR", "des moines": "IA", "salt lake city": "UT",
    "provo": "UT", "billings": "MT", "cheyenne": "WY",
    "fargo": "ND", "sioux falls": "SD", "knoxville": "TN",
    "ann arbor": "MI", "grand rapids": "MI", "bloomington": "IN",
    "eugene": "OR", "salem": "OR", "boulder": "CO",
    "tempe": "AZ", "santa fe": "NM", "rochester": "NY",
    "albany": "NY", "syracuse": "NY", "worcester": "MA",
    "cambridge": "MA", "springfield": "MA", "naperville": "IL",
    "allentown": "PA", "harrisburg": "PA", "annapolis": "MD",
    "bethesda": "MD", "rockville": "MD", "alexandria": "VA",
    "arlington": "VA", "west palm beach": "FL",
    "fort lauderdale": "FL", "tallahassee": "FL",
}

_CITY_ALIAS = {
    "new york city": "New York", "nyc": "New York", "la": "Los Angeles",
    "sf": "San Francisco", "philly": "Philadelphia", "dc": "Washington",
    "sd": "San Diego", "chi-town": "Chicago",
}

_DEICTIC_PLACES = {
    "nearby", "near me", "near here", "around me", "around here",
    "here", "there", "local", "my location", "my area", "i", "i'm",
    "i'll", "i've", "i'd", "we", "me", "you", "it", "find", "search",
}
_CAP_LEAD = {
    "i", "find", "get", "calculate", "what", "how", "when", "where",
    "who", "which", "give", "tell", "please", "can", "could", "would",
    "is", "are", "do", "does", "show", "retrieve", "search", "analyze",
    "predict", "convert", "compute", "determine", "estimate", "measure",
    "return", "fetch", "list", "book", "generate", "provide", "identify",
    "mix", "solve", "check", "create", "write", "explain", "describe",
    "compare", "evaluate", "use", "using", "also", "and", "but", "the",
    "a", "an",
}
_FIELD_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "from", "with",
    "and", "or", "is", "are", "was", "were", "be", "by", "as", "this",
    "that", "it", "its", "value", "number", "return", "returns", "used",
    "specified", "specify", "given", "required", "optional", "parameter",
    "default", "defaults", "which", "where", "what", "if", "then",
}


def _safe_binder_names():
    """Unit-family helpers from the call binder, or ``None`` without it."""
    try:
        field_family = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'field_family')
        unit_family = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'unit_family')
        wants_fraction = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'wants_fraction')
        return field_family, unit_family, wants_fraction
    except Exception:  # pragma: no cover - binder is part of the package
        return None, None, None


_UNIT_ALIASES = {
    # Vietnamese
    "phút": "minute", "giờ": "hour", "giây": "second", "ngày": "day",
    "tuần": "week", "tháng": "month", "năm": "year",
    # Spanish / Portuguese / Italian / French / German
    "minuto": "minute", "minutos": "minute", "hora": "hour",
    "horas": "hour", "segundo": "second", "segundos": "second",
    "día": "day", "días": "day", "semana": "week", "semanas": "week",
    "mes": "month", "meses": "month", "año": "year", "años": "year",
    "heure": "hour", "heures": "hour", "seconde": "second",
    "secondes": "second", "jour": "day", "jours": "day",
    "stunde": "hour", "stunden": "hour", "minute": "minute",
    "minuten": "minute", "sekunde": "second", "sekunden": "second",
    "tag": "day", "tage": "day", "minuti": "minute", "ore": "hour",
    "ore": "hour",
}


def _unit_info(word):
    """(family, factor-to-canonical) for a written unit, or (None, None)."""
    family_fn = _safe_binder_names()[1]
    w = str(word or "").strip().lower().rstrip(".")
    w = _UNIT_ALIASES.get(w, w)
    if w in ("km/h", "kph", "mph", "m/s"):
        return "speed", None
    if w and w[-1] in ("²", "³"):
        w = w[:-1]
    family = family_fn(w) if family_fn else None
    factor = None
    if w in _TARGET_WORDS:
        fam, factor = _TARGET_WORDS[w]
        family = family or fam
    else:
        uf = _unit_factor(word)
        if uf:
            family = family or uf[0]
            factor = uf[1]
    return family, factor


def _field_terms(text, stop=True):
    words = re.findall(r"[a-z]+", str(text or "").lower().replace("_", " "))
    return {w for w in words if len(w) >= 3 and (not stop or w not in _FIELD_STOP)}


def _field_terms_split(arg, prop):
    name = _field_terms(arg)
    desc = _field_terms((prop or {}).get("description")) - name
    return name, desc


def _number_mentions(text):
    """Figures with optional magnitude and unit, in source order."""
    text = str(text or "")
    out = []
    rx = re.compile(
        r"(?<![\w.])([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"(?![\d])(?!\.\d)\s*"
        r"(?:(thousand|million|billion|trillion)\b)?\s*")
    for m in rx.finditer(text):
        raw = m.group(1).replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        mag = (m.group(2) or "").lower()
        if mag:
            value *= _MAGNITUDE[mag]
        value = int(value) if float(value).is_integer() else value
        um = re.match(r"\s*(?:(?:square|sq\.?|cubic)\s+)?"
                      r"([%\u00b0\u00b5\u03bc\u00b2\u00b3]|[^\W\d_]{1,12})"
                      r"(?![^\W\d_])", text[m.end():])
        unit = um.group(1) if um else ""
        family, factor = _unit_info(unit) if unit else (None, None)
        if unit and family is None and unit != "%":
            unit = ""  # a following ordinary word ("3 bedrooms") is not a unit
        end = m.end() + (um.end() if um and unit else 0)
        out.append({"value": value, "unit": unit, "family": family,
                    "factor": factor, "start": m.start(), "end": end,
                    "surface": text[m.start():end]})
    return out


def _field_family(arg, prop):
    family_fn = _safe_binder_names()[0]
    if not family_fn:
        return None
    return family_fn(arg, str((prop or {}).get("description") or ""))


def _wants_fraction(arg, prop):
    frac_fn = _safe_binder_names()[2]
    desc = str((prop or {}).get("description") or "")
    if frac_fn and frac_fn(arg, desc):
        return True
    # an interest/discount/growth rate is written as a percent but stored
    # as a decimal fraction
    words = set(re.findall(r"[a-z]+", (str(arg) + " " + desc).lower()
                           .replace("_", " ")))
    return bool(words & {"rate", "interest", "discount", "growth", "yield",
                         "return", "tax"}) and bool(
        words & {"rate", "percent", "percentage", "decimal"})


_DIM_FAMILY = {"len": "length", "mass": "mass", "time": "time"}


def _target_info(prop):
    """(unit family, factor) the schema says the stored value is in."""
    target = _target_unit(prop)
    if not target:
        return None
    return _DIM_FAMILY.get(target[0], target[0]), target[1]


_GENERIC_FIELD_WORDS = {
    "value", "values", "number", "count", "total", "amount", "name",
    "id", "type", "result", "data", "item", "list", "input", "output",
}
_CONNECT_GAP = re.compile(
    r"^[\s,;:=.\-$]*"
    r"(?:(?:of|is|are|as|to|in|at|equals?|equal|about|approximately|"
    r"roughly|around|approx|the|a|an|up|maximum|max|least|most|"
    r"be|being|was|were)"
    r"[\s,;:=.\-$]*)*$", re.I)


def _directional_hits(query, term, mentions):
    """Mentions a field word directly names ("height of 5", "is 8.5m")."""
    hits = []
    for m in re.finditer(
            r"(?<![A-Za-z])" + re.escape(term) + r"(?:s|es)?(?![A-Za-z])",
            query, re.I):
        left = None
        for mention in mentions:
            if mention["end"] <= m.start() \
                    and m.start() - mention["end"] <= 2 \
                    and re.match(r"^[\s-]*$", query[mention["end"]:m.start()]):
                left = mention
        if left is not None:
            hits.append(left)
            continue
        for mention in mentions:
            gap = query[m.end():mention["start"]]
            if 0 <= mention["start"] - m.end() <= 60 \
                    and _CONNECT_GAP.match(gap):
                hits.append(mention)
                break
    return hits


def _mention_scores(query, arg, prop, mentions):
    """Per-mention support: its local field word(s) and unit family."""
    name, desc = _field_terms_split(arg, prop)
    scores = {id(m): 0 for m in mentions}
    for term in name:
        weight = 1 if term in _GENERIC_FIELD_WORDS else 3
        for mention in _directional_hits(query, term, mentions):
            scores[id(mention)] += weight
    del desc
    family = _field_family(arg, {})
    if family == "time" and re.search(r"_per_(?:year|second|minute|hour|day)",
                                      str(arg).lower()):
        family = None
    if family:
        for mention in mentions:
            if mention["family"] == family:
                scores[id(mention)] += 4
    return scores


def _candidate_value(mention, arg, prop):
    value = mention["value"]
    if mention["unit"] == "%" and _wants_fraction(arg, prop):
        value = value / 100.0
        return int(value) if float(value).is_integer() else value
    target = _target_info(prop)
    if target and mention["factor"] and mention["family"] == target[0]:
        converted = value * mention["factor"] / target[1]
        return int(converted) if float(converted).is_integer() else converted
    return value


def _same_number(current, candidate):
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return False
    return abs(float(current) - float(candidate)) <= max(
        1e-9, abs(float(candidate)) * 1e-6)


def _compound_candidate(query, mention, mentions, arg, prop):
    """A run of same-dimension units converts and sums ("5ft 10in")."""
    value = _candidate_value(mention, arg, prop)
    target = _target_info(prop)
    if not target or mention["family"] != target[0]:
        return value
    end = mention["end"]
    for nxt in mentions:
        if nxt["start"] <= mention["start"] or nxt["start"] < end:
            continue
        gap = query[end:nxt["start"]]
        if not re.match(r"^[\s,]*(?:and[\s,]*)?$", gap, re.I):
            break
        if nxt["family"] != target[0] or not nxt["factor"]:
            break
        part = nxt["value"] * nxt["factor"] / target[1]
        value += part
        end = nxt["end"]
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value


def _ordinal_index(arg):
    """The 1-based position in a numbered field name ("side2" -> 2)."""
    m = re.search(r"(?<![0-9])([1-9]\d?)$", str(arg))
    return int(m.group(1)) if m else None


def _coordinated_runs(query, mentions):
    """Runs of figures joined by commas/units/"and" ("5 units, 4 and 3")."""
    runs = []
    for mention in mentions:
        if runs:
            prev = runs[-1][-1]
            gap = query[prev["end"]:mention["start"]]
            if re.match(r"^[\s,]*(?:and\s+)?(?:[A-Za-z%\u00b0\u00b5\u03bc"
                        r"\u00b2\u00b3]+[\s,]*)?(?:and\s+)?$", gap, re.I):
                runs[-1].append(mention)
                continue
        runs.append([mention])
    return runs


_FIELD_ROLES = {"field", "column", "key", "attribute", "property", "name"}
_OP_ROLES = {"operation", "operator", "op", "comparison", "condition",
             "comparator"}
_VALUE_ROLES = {"value", "val", "expected", "operand"}


def _role_key(subprops, roles):
    for key in subprops or ():
        tokens = set(re.findall(r"[a-z]+", str(key).lower().replace("_", " ")))
        if tokens & roles:
            return key
    return None


def _clause_value(value):
    value = str(value or "").strip().strip(".,;")
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value.strip()


def _parse_where_conditions(query):
    """(field, operation, value) clauses after a WHERE keyword."""
    m = re.search(r"\bwhere\b(.*)$", str(query or ""), re.I)
    if not m:
        return []
    parts = re.split(r"\s+(?:and|or)\s+", m.group(1), flags=re.I)
    phrases = (
        ("greater than or equal to", ">="), ("less than or equal to", "<="),
        ("greater than", ">"), ("less than", "<"), ("more than", ">"),
        ("fewer than", "<"), ("not equal to", "!="), ("equal to", "="),
        ("equals", "="), ("at least", ">="), ("at most", "<="),
        ("is", "="), ("are", "="),
    )
    out = []
    for part in parts:
        p = part.strip().strip(".;")
        if not p:
            continue
        field = op = val = None
        sm = re.match(r"^(.*?)\s*(>=|<=|!=|=|>|<)\s*(.+)$", p)
        if sm:
            field, op, val = sm.group(1), sm.group(2), sm.group(3)
        else:
            for phrase, symbol in phrases:
                pm = re.match(
                    r"^(.*?)\s+(?:(?:is|are)\s+)?"
                    + re.escape(phrase) + r"\s+(.+)$", p, re.I)
                if pm:
                    field, op, val = pm.group(1), symbol, pm.group(2)
                    break
        if not field or not val:
            continue
        field = re.sub(r"^(?:the|a|an)\s+", "",
                       field.strip().strip("'\"")).strip()
        if not field:
            continue
        out.append((field, op, _clause_value(val)))
    return out


def _table_from_query(query):
    text = str(query or "")
    m = re.search(r"\b(?:from|in|into)\s+(?:the\s+)?['\"]?"
                  r"([A-Za-z_][\w.]*)\s+table\b", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"\btable\s+(?:named|called\s+)?['\"]?"
                  r"([A-Za-z_][\w.]*)['\"]?", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"\b(?:records?|rows?|data)\s+(?:for|in|from|of)\s+"
                  r"(?:the\s+)?([a-z][\w]+)\b", text, re.I)
    if m and m.group(1).lower() not in (
            "database", "db", "table", "records", "the"):
        return m.group(1)
    return None


def _database_from_query(query):
    text = str(query or "")
    m = re.search(r"\bfrom\s+(?:the\s+)?['\"]?"
                  r"([A-Za-z_][\w.]*)['\"]?\b", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"\b(?:in|using)\s+(?:the\s+)?['\"]?"
                  r"([A-Za-z_][\w.]*)['\"]?\s+(?:database|db)\b",
                  text, re.I)
    return m.group(1) if m else None


def _repair_db_roles(query, props, args):
    """A table/database name is the noun that follows its SQL cue."""
    table = _table_from_query(query)
    database = _database_from_query(query)
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        tokens = set(re.findall(r"[a-z]+", str(arg).lower().replace("_", " ")))
        if table and "table" in tokens:
            args[arg] = table
        if database and (tokens & {"database", "db", "schema"}
                         or "database" in tokens):
            args[arg] = database


def _repair_nested_objects(query, props, args):
    """Reassign a nested object's fields from the phrase each field names."""
    text = str(query or "")
    quoted = _quoted_spans(text)
    entities = _entities(text)
    for arg, prop in props.items():
        if schema_type(prop) not in ("object", "dict", "map", "hashmap"):
            continue
        subprops = prop.get("properties") or {}
        if not subprops:
            continue
        cur = args.get(arg) if isinstance(args.get(arg), dict) else {}
        updated = dict(cur)
        changed = False
        for sub, sprop in subprops.items():
            if schema_type(sprop) != "string":
                continue
            desc = str((sprop or {}).get("description") or "")
            tokens = set(re.findall(
                r"[a-z]+", (str(sub) + " " + desc).lower().replace("_", " ")))
            cand = None
            if tokens & {"school", "university", "college", "institute",
                         "academy", "institution", "organization", "org"}:
                for span in sorted(quoted, key=len, reverse=True):
                    if re.search(r"\b(?:school|university|college|institute"
                                 r"|academy)\b", span, re.I):
                        cand = span
                        break
                if cand is None:
                    schools = [v for v, s, _e in entities
                               if re.search(r"\b(?:school|university|"
                                            r"college|institute|academy)\b",
                                            v, re.I)]
                    if schools:
                        cand = schools[0]
            elif tokens & {"department", "subject", "field", "major", "course",
                           "discipline"}:
                m = re.search(
                    r"\b(?:studying|study|studies|majoring in|major in|"
                    r"specializing in|department of|subject of|field of)\s+"
                    r"([A-Za-z][\w-]*)", text, re.I)
                if m:
                    rest = re.match(r"((?:\s+[A-Z][\w-]*)*)",
                                    text[m.end():]).group(1)
                    cand = (m.group(1) + rest).strip()
            if cand and updated.get(sub) != cand:
                updated[sub] = cand
                changed = True
        if changed:
            args[arg] = updated


def _repair_condition_lists(query, props, args):
    """A WHERE clause becomes the schema's list of condition objects."""
    clauses = _parse_where_conditions(query)
    if not clauses:
        return
    for arg, prop in props.items():
        if schema_type(prop) not in ("array", "list", "tuple", "set"):
            continue
        items = prop.get("items") if isinstance(prop, dict) else None
        if not isinstance(items, dict):
            continue
        sub = items.get("properties")
        if not isinstance(sub, dict) or not sub:
            continue
        field_key = _role_key(sub, _FIELD_ROLES) or next(iter(sub))
        op_key = _role_key(sub, _OP_ROLES)
        value_key = _role_key(sub, _VALUE_ROLES)
        if not op_key or not value_key:
            continue
        rows = []
        for field, op, val in clauses:
            row = {field_key: field, op_key: op, value_key: val}
            op_prop = sub.get(op_key) or {}
            choices = [v for v in (op_prop.get("enum") or [])]
            if choices:
                hit = next((v for v in choices
                            if str(v).lower() == str(op).lower()), None)
                if hit is None:
                    continue
                row[op_key] = hit
            val_prop = sub.get(value_key) or {}
            row[value_key] = normalize_value(val, val_prop)
            rows.append(row)
        if rows:
            args[arg] = rows


_LIST_CUE = re.compile(
    r"\b(?:including|such as|especially|namely|uses?|using|contains?|"
    r"consists of|made (?:with|of)|features?|featuring|serves?|offers?|"
    r"includes?|remove|delete|add|drop|buy|order|ordering)\s+", re.I)
_LIST_BREAK = re.compile(r"\s*(?:,|;|\band\b|&)\s*", re.I)
_LIST_TAIL_STOP = re.compile(r"\s+(?:to|for|in|at|on|with|from|by|that|"
                             r"which|who|where|when)\s+", re.I)
_LIST_LEAD = {"the", "a", "an", "my", "your", "our", "their", "his", "her",
              "its", "this", "that", "these", "those", "some", "any", "all"}


def _strip_list_item(item):
    words = str(item or "").strip().strip(".,;:!?'\"").split()
    while words and words[0].lower() in _LIST_LEAD:
        words.pop(0)
    return " ".join(words).strip()


def _enum_phrase(phrase, choices):
    low = str(phrase or "").lower().strip()
    if not low:
        return None
    toks = [t for t in re.findall(r"[a-z0-9]+", low) if len(t) >= 3]
    stems = {t[:5] for t in toks}
    best = None
    for choice in choices:
        c = str(choice).lower()
        if c == low or c.replace("-", " ") == low.replace("-", " "):
            return choice
        ctoks = [t for t in re.findall(r"[a-z0-9]+", c) if len(t) >= 3]
        if not ctoks:
            continue
        if all(t[:5] in stems for t in ctoks) and                 all(c[:5] in {x[:5] for x in toks} for c in ctoks):
            best = choice
        elif len(ctoks) >= 2 and any(
                len(t) >= 6 and t[:5] in stems for t in ctoks):
            best = best or choice
    return best


def _enum_hit(query, choices, exclude=None):
    """First declared choice the request names (prefix-tolerant for words)."""
    q = str(query or "")
    for choice in choices:
        text = str(choice)
        if exclude is not None and text.lower() == str(exclude).lower():
            continue
        if len(text) <= 2:
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(text)
                         + r"(?![A-Za-z0-9])", q):
                return choice
            continue
        pat = re.escape(text).replace(r"\-", "[- ]")
        if re.search(r"(?<![\w])" + pat + r"(?![\w])", q, re.I):
            return choice
        if len(text) >= 5 and re.search(
                r"(?<![\w])" + pat + r"[a-z]{0,3}(?![\w])", q, re.I):
            return choice
    return None


def _cue_lists(query):
    """Comma/and lists introduced by a list cue ("including a, b and c")."""
    out = []
    for m in _LIST_CUE.finditer(query):
        tail = query[m.end():]
        # stop at a clause boundary or sentence punctuation
        end = len(tail)
        for sm in re.finditer(r"[.;!?\n]", tail):
            end = min(end, sm.start())
        stop = _LIST_TAIL_STOP.search(tail)
        if stop:
            end = min(end, stop.start())
        body = tail[:end].strip()
        if not body or len(body) > 160:
            continue
        items = [_strip_list_item(x)
                 for x in _LIST_BREAK.split(body)]
        items = [x for x in items if x and len(x) <= 50]
        if items:
            out.append(items)
    return out


def _repair_list_values(query, props, args):
    """Rebuild scalar list arguments from the list the request states."""
    cues = _cue_lists(query)
    for arg, prop in props.items():
        if schema_type(prop) not in ("array", "list", "tuple", "set"):
            continue
        items_schema = prop.get("items") if isinstance(prop, dict) else None
        if not isinstance(items_schema, dict):
            continue
        item_type = schema_type(items_schema)
        if item_type in ("object", "dict", "array", "list"):
            continue
        lname = str(arg).lower()
        ldesc = str((prop or {}).get("description") or "").lower()
        if ("coordinate" in lname or "latitude" in ldesc
                or "longitude" in ldesc):
            continue
        cur = args.get(arg)
        choices = [v for v in (items_schema.get("enum") or [])
                   if isinstance(v, (str, int, float, bool))]
        parsed = None
        if choices:
            vals = []
            qwords = set(re.findall(r"[a-z]+", query.lower()))
            qstems = {w[:5] for w in qwords}
            generic = {"section", "room", "area", "service", "services",
                       "hours", "inside", "access"}
            for choice in choices:
                text = str(choice)
                if len(text) <= 2:
                    hit = re.search(r"(?<![A-Za-z0-9])" + re.escape(text)
                                    + r"(?![A-Za-z0-9])", query) is not None
                else:
                    pat = re.escape(text).replace(r"\-", "[- ]")
                    hit = re.search(r"(?<![\w])" + pat + r"(?![\w])",
                                    query, re.I) is not None
                if hit:
                    vals.append(choice)
                    continue
                ctoks = [t for t in re.findall(r"[a-z]{4,}",
                                               text.lower())
                         if t not in generic]
                if ctoks and all(t[:5] in qstems for t in ctoks):
                    vals.append(choice)
                elif len(ctoks) >= 2 and any(
                        len(t) >= 6 and t[:5] in qstems for t in ctoks):
                    vals.append(choice)
            if vals:
                parsed = vals
        fname = str(arg).lower()
        fdesc = str((prop or {}).get("description") or "").lower()
        if parsed is None and isinstance(cur, (list, type(None))) and (
                set(re.findall(r"[a-z]+", fname + " " + fdesc))
                & {"item", "items", "food", "foods", "ingredient",
                   "ingredients", "topping", "toppings", "product",
                   "products"}):
            quotes = [(span, start) for span, start, _e in
                      _quoted_spans_with_pos(query)]
            picked = []
            for span, start in quotes:
                before = query[max(0, start - 12):start].lower()
                if re.search(r"\bfrom\s*$", before):
                    continue
                if re.match(r"https?://", span):
                    continue
                picked.append(span)
            if picked:
                parsed = picked
        if parsed is None and cues:
            # the cue nearest the end usually names this argument's list
            for cand in reversed(cues):
                mapped = []
                if choices:
                    for phrase in cand:
                        hit = _enum_phrase(phrase, choices)
                        if hit is not None:
                            mapped.append(hit)
                    if len(mapped) == len(cand):
                        parsed = mapped
                        break
                else:
                    parsed = cand
                    break
        if parsed and parsed != cur:
            cur_set = {str(x).strip().lower() for x in cur} \
                if isinstance(cur, list) else set()
            par_set = {str(y).strip().lower() for y in parsed}
            if cur_set == par_set:
                continue  # same items in the planner's order
            if isinstance(cur, list) and cur and cur_set <= par_set:
                args[arg] = parsed
            elif not isinstance(cur, list) or not cur or not cur_set <= par_set:
                args[arg] = parsed
    # quantities correspond positionally to the sibling items list
    for arg, prop in props.items():
        name = str(arg).lower()
        if "quantit" not in name and "count" not in name:
            continue
        if schema_type(prop) not in ("array", "list", "tuple", "set"):
            continue
        items_schema = prop.get("items") if isinstance(prop, dict) else None
        if not isinstance(items_schema, dict):
            continue
        if schema_type(items_schema) not in ("integer", "int", "number"):
            continue
        cur = args.get(arg)
        siblings = [v for k, v in args.items()
                    if k != arg and isinstance(v, list) and v
                    and str(k).lower() not in (name,)]
        if not siblings:
            continue
        items = siblings[0]
        counts = []
        word_nums = dict(_NUMBER_WORDS)
        word_nums.update({"a": 1, "an": 1, "single": 1, "pair": 2})
        for item in items:
            if not isinstance(item, str):
                counts = []
                break
            hit = None
            for m in re.finditer(
                    r"\b([A-Za-z]+|\d+)\s+['\"]?" + re.escape(item),
                    query, re.I):
                raw = m.group(1).lower()
                if raw.isdigit():
                    hit = int(raw)
                elif raw in word_nums:
                    hit = word_nums[raw]
                if hit is not None:
                    break
            counts.append(hit)
        valid = isinstance(cur, list) and cur and all(
            isinstance(x, (int, float)) and not isinstance(x, bool)
            for x in cur) and len(cur) == len(items)
        if counts and all(c is not None for c in counts):
            args[arg] = counts
        elif not valid:
            args[arg] = [1] * len(items)


def _repair_coordinate_lists(query, props, args):
    """Coordinates are one or more (x, y) pairs, not a flat number list."""
    for arg, prop in props.items():
        if schema_type(prop) not in ("array", "list", "tuple", "set"):
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        if not ("coordinate" in name or "coordinates" in desc
                or "latitude" in desc or "longitude" in desc):
            continue
        pairs = []
        for m in re.finditer(
                r"\bcoordinates?\b\s*(?:of|:)?\s*\[?\s*"
                r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?",
                query, re.I):
            pairs.append((float(m.group(1)), float(m.group(2))))
        for m in re.finditer(
                r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*"
                r"(-?\d+(?:\.\d+)?)\s*\]", query):
            pair = (float(m.group(1)), float(m.group(2)))
            if pair not in pairs:
                pairs.append(pair)
        for m in re.finditer(
                r"latitude\s*[:=]?\s*(-?\d+(?:\.\d+)?)[^\d-]+"
                r"longitude\s*[:=]?\s*(-?\d+(?:\.\d+)?)", query, re.I):
            pair = (float(m.group(1)), float(m.group(2)))
            if pair not in pairs:
                pairs.append(pair)
        for m in re.finditer(
                r"longitude\s*[:=]?\s*(-?\d+(?:\.\d+)?)[^\d-]+"
                r"latitude\s*[:=]?\s*(-?\d+(?:\.\d+)?)", query, re.I):
            pair = (float(m.group(2)), float(m.group(1)))
            if pair not in pairs:
                pairs.append(pair)
        if not pairs:
            continue
        items_schema = prop.get("items") if isinstance(prop, dict) else None
        if isinstance(items_schema, dict) and schema_type(items_schema) in (
                "array", "list"):
            args[arg] = [[int(a) if a.is_integer() else a,
                          int(b) if b.is_integer() else b] for a, b in pairs]
        else:
            flat = []
            for a, b in pairs:
                flat.extend([int(a) if a.is_integer() else a,
                             int(b) if b.is_integer() else b])
            args[arg] = flat


def _repair_ordinal_lists(query, props, args):
    """vector1/vector2 take bracket literals in the order they are stated."""
    lits = []
    for m in re.finditer(
            r"\[\s*([-+]?\d+(?:\.\d+)?(?:\s*,\s*"
            r"[-+]?\d+(?:\.\d+)?)+)\s*\]", query):
        vals = []
        for raw in m.group(1).split(","):
            num = float(raw.strip())
            vals.append(int(num) if num.is_integer() else num)
        lits.append(vals)
    if not lits:
        return
    for arg, prop in props.items():
        if schema_type(prop) not in ("array", "list"):
            continue
        items_schema = prop.get("items") if isinstance(prop, dict) else None
        if not isinstance(items_schema, dict):
            continue
        if schema_type(items_schema) not in (
                "integer", "int", "number", "float", "double"):
            continue
        ordinal = _ordinal_index(arg)
        if not ordinal or ordinal > len(lits):
            continue
        args[arg] = list(lits[ordinal - 1])


def _address_spans(query):
    """Street-address spans: "2020 Addison Street, Berkeley, CA, USA"."""
    text = str(query or "")
    spans = []
    for span in _quoted_spans(text):
        if re.search(r"\d", span) and re.search(
                r"\b(?:street|st|avenue|ave|road|rd|boulevard|blvd|drive|"
                r"dr|lane|ln|way|court|ct|place|pl)\b", span, re.I):
            spans.append(span.strip(" .,;"))
    street = re.compile(
        r"\b(\d+[A-Za-z]?\s+(?:[A-Z][\w.'-]*\s+){1,4}"
        r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|"
        r"Drive|Dr\.?|Lane|Ln\.?|Way|Court|Ct\.?|Place|Pl\.?))\b",
        re.I)
    for m in street.finditer(text):
        parts = [m.group(1).strip()]
        rest = text[m.end():]
        # collect following comma-separated city/state/zip/country pieces
        pos = 0
        for cm in re.finditer(r"\s*,\s*([^,.;\n]+)", rest):
            if cm.start() != pos:
                break
            seg = cm.group(1).strip()
            if not seg or len(seg) > 40:
                break
            if not re.match(r"^(?:[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*)*"
                            r"(?:\s+\d{5})?|[A-Z]{2}|\d{5})$", seg):
                break
            parts.append(seg)
            pos = cm.end()
            if re.match(r"^(?:USA|US|UK|United States|Canada)$", seg):
                break
        span = ", ".join(parts)
        if span not in spans:
            spans.append(span)
    return spans


def _repair_addresses(query, props, args, required=()):
    """Address-like slots take the full street address the request states."""
    spans = _address_spans(query)
    if not spans:
        return
    used = {str(v).strip().lower() for k, v in args.items()
            if isinstance(v, str)}
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        if not (name in ("loc", "location", "address", "start", "end",
                         "origin", "destination", "start_location",
                         "end_location", "from", "to")
                or "address" in name or "address" in desc
                or "location" in desc and "format" in desc):
            continue
        cur = args.get(arg)
        other_vals = {str(v).strip().lower() for k, v in args.items()
                      if k != arg and isinstance(v, str)}
        for span in spans:
            low = span.lower()
            if isinstance(cur, str):
                c = cur.strip().lower()
                if c and (c == low or (c in low and len(low) > len(c)
                                       and re.match(r"\d", span))):
                    args[arg] = span
                    break
                if c and c not in low and (c in other_vals
                                           or not grounded_soft(cur, query)):
                    args[arg] = span
                    break
            elif arg in required or cur is None:
                args[arg] = span
                break
        used.update(v.lower() for v in [args.get(arg)] if isinstance(v, str))


def _quoted_spans_with_pos(text):
    return [(m.group(1), m.start(), m.end())
            for m in re.finditer(r"(?<![A-Za-z])['\"]([^'\"]{1,200})['\"]"
                                 r"(?![A-Za-z])", str(text or ""))]


def _repair_quoted_roles(query, props, args, required=()):
    """Quoted values named by an explicit cue belong to that field."""
    text = str(query or "")
    quoted = _quoted_spans_with_pos(text)
    if not quoted:
        return
    used = {str(v).strip().lower() for v in args.values()
            if isinstance(v, str)}
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        toks = set(re.findall(r"[a-z]+", name.replace("_", " ")))
        cur = args.get(arg)
        target = None
        if toks & {"base", "branch", "source", "ref", "repository", "repo"}:
            for span, start, _end in quoted:
                before = text[max(0, start - 28):start].lower()
                if re.search(r"(?:based on|based upon|from|off|on|"
                             r"based\W*|\u57fa\u4e8e)\s*$", before):
                    target = span
        if target is None and toks & {"name", "title", "label"}:
            for span, start, _end in quoted:
                before = text[max(0, start - 24):start].lower()
                if re.search(r"(?:named|called|titled|name|id|"
                             r"\u540d\u4e3a)\s*$", before):
                    target = span
        if target is not None and cur != target:
            args[arg] = target
            used.add(target.lower())
            continue
        if arg in required and (cur is None or not str(cur).strip()):
            # a required quoted value not claimed by another field
            free = [span for span, _s, _e in quoted
                    if span.strip().lower() not in used]
            if len(free) == 1 and not (
                    _is_date_like(free[0])
                    or toks & {"url", "command", "content", "text",
                               "message", "address"}):
                args[arg] = free[0]
                used.add(free[0].lower())


def _repair_string_entities(query, props, args, required=()):
    """A name/company/type slot keeps the entity, not the clause around it."""
    entities = [v for v, _s, _e in _entities(query)]
    used = {str(v).strip().lower() for k, v in args.items()
            if isinstance(v, str)}
    name_like = {"name", "company", "game", "product", "brand",
                 "organization", "org", "artist", "title", "species",
                 "religion", "era", "planet", "book", "platform", "gas",
                 "substance", "material", "chemical", "element", "fluid",
                 "compound", "genre", "cuisine", "movie", "song"}
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        if _is_date_like(args.get(arg)):
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        toks = set(re.findall(r"[a-z]+", name.replace("_", " ")))
        if toks & {"location", "loc", "place", "area", "region", "city",
                   "state", "country", "destination", "origin", "address",
                   "url", "unit", "command", "content", "text", "body",
                   "message", "description", "id", "genre"}:
            continue
        cur = args.get(arg)
        if not isinstance(cur, str) or not cur.strip():
            continue
        if cur.strip().lower() in {
                "dontcare", "any", "none", "all", "null", "n/a", "na"}:
            continue
        choices = enum_candidates(prop)
        if choices and cur.strip().lower() in {
                str(c).strip().lower() for c in choices}:
            continue
        if any(cur.strip().lower() == q.strip().lower()
               for q in _quoted_spans(query)):
            continue
        low = cur.strip().lower()
        # trim trailing clause text after a leading stated entity
        trimmed = False
        if toks & name_like:
            for ent in sorted(entities, key=len, reverse=True):
                if not cur.startswith(ent) or len(cur) <= len(ent) + 1:
                    continue
                rest = cur[len(ent):]
                if not rest.startswith(" "):
                    continue
                first = rest.strip().split()[0].lower().strip(".,;:")
                if first and first not in {
                        "del", "de", "la", "le", "van", "von", "der", "da",
                        "di", "bin", "al", "el"}:
                    args[arg] = ent
                    trimmed = True
                    break
        if not trimmed:
            # a substance/gas value leaked from a neighbouring figure clause
            if toks & name_like and (
                    not grounded_soft(cur, query)
                    or any(w in low for w in (" is ", " of ", " from ",
                                              " with ", " on "))):
                if toks & {"gas", "substance", "material", "chemical",
                           "element", "fluid", "compound"}:
                    m = re.search(r"\b(?:for|of|with|in)\s+"
                                  r"([a-z][\w-]+)", query, re.I)
                    if m and m.group(1).lower() not in _LIST_LEAD:
                        args[arg] = m.group(1)
                elif not grounded_soft(cur, query):
                    for ent in entities:
                        if ent.lower() not in used:
                            args[arg] = ent
                            break
        # a location slot that only repeats another argument's value
        if toks & {"location", "loc", "place", "city"}:
            cur = args.get(arg)
            if isinstance(cur, str) and cur.strip().lower() in used - {
                    cur.strip().lower()}:
                pick = _pick_entity(query, used)
                if pick:
                    args[arg] = pick


def _repair_time_expressions(query, props, args, required=()):
    """A missing duration/months slot reads 'past decade' / 'next month'."""
    for arg, prop in props.items():
        if schema_type(prop) not in ("integer", "int", "number", "float",
                                     "double", "decimal"):
            continue
        if args.get(arg) is not None:
            continue
        family = _field_family(arg, {})
        if family != "time":
            continue
        text = str(query or "")
        m = re.search(
            r"\b(?:past|last|previous|next|coming|over the past|"
            r"within the next|for the next)\s+"
            r"(decade|century|month|year|week|day)\b", text, re.I)
        if not m:
            m = re.search(r"\b(decade|century)\b", text, re.I)
        if not m:
            continue
        word = m.group(1).lower()
        value, unit = {
            "decade": (10, "year"), "century": (100, "year"),
            "month": (1, "month"), "year": (1, "year"),
            "week": (1, "week"), "day": (1, "day"),
        }[word]
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        target = None
        for cand in ("year", "month", "week", "day", "hour", "minute",
                     "second"):
            if re.search(r"\b" + cand + r"s?\b", name + " " + desc):
                target = cand
                break
        if target is None or target == unit:
            args[arg] = value
        else:
            days = {"year": 365.0, "month": 30.4375, "week": 7.0,
                    "day": 1.0}
            if unit in days and target in days:
                conv = value * days[unit] / days[target]
                args[arg] = int(conv) if float(conv).is_integer() else conv


def _repair_answer_text(query, props, args):
    """An answer/response slot takes the answer prose after its cue."""
    text = str(query or "")
    m = re.search(r"(?:answer(?:\s+to\s+the\s+question)?|question)"
                  r"\s*:\s*(.+)$", text, re.I | re.S)
    if not m:
        return
    body = m.group(1).strip()
    body = re.sub(r"^\*\*|\*\*$", "", body).strip()
    if not body:
        return
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        toks = set(re.findall(r"[a-z]+",
                              (str(arg) + " " + str((prop or {}).get(
                                  "description") or "")).lower()))
        if not (toks & {"answer", "response", "reply"}):
            continue
        cur = args.get(arg)
        if not isinstance(cur, str) or cur.strip() not in body \
                or len(body) > len(str(cur)):
            args[arg] = body


def _repair_missing_queries(query, props, args, required=()):
    """A required query/search slot the planner left empty is the request."""
    text = str(query or "").strip()
    cleaned = re.sub(
        r"^\s*(?:please\s+)?(?:search\s+(?:memory\s+)?for|search|"
        r"look\s+up|find|recall|remember|get)\s+", "", text,
        flags=re.I).strip()
    for arg, prop in props.items():
        if schema_type(prop) != "string" or arg in args:
            continue
        if arg not in required:
            continue
        toks = set(re.findall(r"[a-z]+", str(arg).lower().replace("_", " ")))
        desc = str((prop or {}).get("description") or "").lower()
        if toks & {"query", "search", "prompt", "term"} \
                and ("query" in arg.lower() or "search" in desc
                     or "query" in desc or "prompt" in desc):
            args[arg] = cleaned or text


def _repair_named_roles(query, props, args):
    """A venue/restaurant/repository slot takes the name after its cue."""
    text = str(query or "")
    quoted = [q.strip().lower() for q in _quoted_spans(text)]
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        toks = set(re.findall(r"[a-z]+", name.replace("_", " ")))
        cur = args.get(arg)
        if toks & {"restaurant", "venue", "store", "brewery", "merchant",
                   "shop"}:
            bad = not isinstance(cur, str) or not cur.strip() \
                or cur.strip().lower() in quoted \
                or not grounded_soft(cur, text)
            if bad:
                m = re.search(r"\bfrom\s+([A-Za-z][\w' -]{1,40})",
                              text, re.I)
                if m:
                    cand = m.group(1).strip().rstrip(".,;")
                    if cand:
                        args[arg] = cand
        elif toks & {"repository", "repo"}:
            if not isinstance(cur, str) or not grounded_soft(cur, text):
                m = re.search(r"\b(?:repository|repo)\s+['\"]?"
                              r"([\w./-]+)['\"]?", text, re.I)
                if m:
                    args[arg] = m.group(1)


_ACTION_VERBS = {
    "delete": ("remove", "delete", "erase", "clear", "drop", "dismiss"),
    "add": ("add", "create", "new", "insert", "append"),
    "update": ("update", "edit", "change", "modify", "rename", "set",
               "move", "reschedule"),
    "get": ("get", "list", "read", "fetch", "retrieve", "search", "find",
            "show"),
    "enable": ("enable", "turn on", "start", "activate", "open"),
    "disable": ("disable", "turn off", "stop", "deactivate", "close"),
    "start": ("start", "begin", "play", "run"),
    "stop": ("stop", "pause", "halt", "end"),
}


def _repair_action_enums(query, props, args):
    """An action/type enum slot reads the verb the request uses."""
    low = str(query or "").lower()
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        toks = set(re.findall(r"[a-z]+", str(arg).lower().replace("_", " ")))
        if not (toks & {"type", "action", "operation", "op", "mode", "verb",
                        "kind"}):
            continue
        choices = [v for v in (prop.get("enum") or [])
                   if isinstance(v, str)]
        if not choices:
            continue
        cur = args.get(arg)
        if isinstance(cur, str) and cur.strip().lower() in {
                c.lower() for c in choices}:
            continue
        canon = {c.lower(): c for c in choices}
        hit = None
        for action, verbs in _ACTION_VERBS.items():
            if action not in canon:
                continue
            for verb in verbs:
                if re.search(r"\b" + re.escape(verb) + r"\b", low):
                    hit = canon[action]
                    break
            if hit:
                break
        if hit:
            args[arg] = hit


def _repair_place_suffix(query, props, args):
    """City/location slots take the City, State suffix the schema asks for."""
    has_split = any(
        any(x in str(k).lower() for x in ("country", "state"))
        for k in props)
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        toks = set(re.findall(r"[a-z]+", name.replace("_", " ")))
        cur = args.get(arg)
        if not isinstance(cur, str) or not cur.strip():
            continue
        if "city" in toks and "," in cur and not has_split and not any(
                k in desc for k in ("format", "state", "country")) \
                and cur.strip().lower() in str(query or "").lower():
            args[arg] = cur.split(",", 1)[0].strip()
        elif (toks & {"location", "city", "area", "where", "where_to",
                      "destination", "origin", "place"}) \
                and not has_split and (
                    "format" in desc or "abbreviated" in desc
                    or "abbrieviated" in desc):
            needs_state = "abbreviat" in desc or "abbrieviat" in desc
            city_part, comma, rest = cur.strip().partition(",")
            if (needs_state or comma) \
                    and city_part.strip().lower() in _CITY_ALIAS:
                args[arg] = _CITY_ALIAS[city_part.strip().lower()] + (
                    "," + rest if comma else "")
                cur = args[arg]
            m = re.search(r"\b" + re.escape(cur.strip()) + r"\s*,\s*"
                          r"([A-Z]{2}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
                          str(query or ""))
            if m and "," not in cur:
                args[arg] = cur.strip() + ", " + m.group(1)
            elif needs_state and "," not in cur \
                    and cur.strip().lower() in _CITY_STATE:
                args[arg] = cur.strip() + ", " + _CITY_STATE[
                    cur.strip().lower()]
            elif needs_state and "," not in cur \
                    and cur.strip().lower() in {
                        a.lower() for a in _STATE_ABBR.values()}:
                cm = re.search(
                    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*,\s*"
                    + re.escape(cur.strip().upper()) + r"\b",
                    str(query or ""))
                if cm:
                    args[arg] = cm.group(1) + ", " + cur.strip().upper()


def _repair_cast_roles(query, props, args):
    """A cast/actor slot takes the performer named after with/starring."""
    text = str(query or "")
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        toks = set(re.findall(
            r"[a-z]+", (str(arg) + " " + str((prop or {}).get(
                "description") or "")).lower().replace("_", " ")))
        if not (toks & {"cast", "actor", "actress", "star", "starring",
                        "lead", "leads"}):
            continue
        cur = args.get(arg)
        if isinstance(cur, str) and cur.strip() and cur.strip().lower() \
                not in {"dontcare", "any", "none"} and grounded_soft(cur, text):
            continue
        m = re.search(r"\b(?:with|starring|featuring|features?|featured|"
                      r"cast(?:ing)?)\s+"
                      r"([A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3})", text)
        if m is None:
            m = re.search(r"\b([A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3})"
                          r"\s+as\s+(?:an?\s+)?(?:actor|actress|cast|"
                          r"star)\b", text)
        if m:
            args[arg] = m.group(1).strip()


_FLAG_KEYS = {
    "kids": ("kid", "kids", "child", "children", "family", "child-friendly",
             "kid-friendly", "family-friendly", "good for kids",
             "suitable for children"),
    "children": ("kid", "kids", "child", "children", "family",
                 "suitable for children", "child-friendly"),
    "family": ("family", "kids", "children", "family-friendly"),
    "free": ("free", "free entry", "no entry fee"),
    "pet": ("pet", "pets", "dog", "dogs", "pet-friendly"),
    "wifi": ("wifi", "wi-fi", "wireless", "internet"),
    "parking": ("parking", "garage"),
    "pool": ("pool",),
    "outdoor": ("outdoor", "outdoors", "patio", "outside", "seating outdoors"),
    "vegetarian": ("vegetarian", "veggie"),
    "vegan": ("vegan",),
    "smoking": ("smoking", "smoke"),
    "laundry": ("laundry", "washing machine"),
    "accessible": ("wheelchair", "accessible", "disabled", "accessibility"),
    "delivery": ("delivery", "deliver"),
    "breakfast": ("breakfast",),
    "beach": ("beach", "beachfront"),
    "available": ("available", "availability"),
}


def _repair_flag_enums(query, props, args):
    """True/False string enums read the positive or negated phrase stated."""
    low = str(query or "").lower()
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        choices = [v for v in (prop.get("enum") or [])
                   if isinstance(v, str)]
        lowered = {c.lower(): c for c in choices}
        if "true" not in lowered and "false" not in lowered:
            continue
        tokens = set(re.findall(
            r"[a-z]+", (str(arg) + " " + str((prop or {}).get(
                "description") or "")).lower().replace("_", " ")))
        words = set()
        for key, cues in _FLAG_KEYS.items():
            if key in tokens or key + "_friendly" in tokens:
                words.update(cues)
        if not words:
            words.update(t for t in re.findall(r"[a-z]{4,}", str(arg).lower())
                         if t not in {"only", "with", "have", "has"})
        positive = None
        negated = False
        for word in words:
            for m in re.finditer(r"(?<![a-z])" + re.escape(word)
                                 + r"(?![a-z])", low):
                before = low[max(0, m.start() - 22):m.start()]
                if re.search(r"\b(?:no|not|without|non|never|exclude|"
                             r"don't|do not|doesn't)\b", before):
                    negated = True
                else:
                    positive = word
        if negated and "false" in lowered:
            if str(args.get(arg)).lower() != "false":
                args[arg] = lowered["false"]
        elif positive and "true" in lowered:
            current = args.get(arg)
            if str(current).lower() != "true":
                args[arg] = lowered["true"]


def _repair_quoted_fields(query, props, args):
    """A quoted value preceded by its field name belongs to that field."""
    text = str(query or "")
    spans = _quoted_spans_with_pos(text)
    quoted_low = {span.strip().lower() for span, _s, _e in spans}
    for span, start, _end in spans:
        before = text[max(0, start - 40):start].lower()
        cut = max(before.rfind("'"), before.rfind('"'))
        if cut >= 0:
            before = before[cut + 1:]
        best = None
        for arg, prop in props.items():
            if schema_type(prop) != "string":
                continue
            tokens = [t for t in re.findall(
                r"[a-z]+", str(arg).lower().replace("_", " "))
                if len(t) >= 3 and t not in {"the", "and", "for", "value",
                                             "data", "item", "items"}]
            for token in tokens:
                if re.search(r"(?<![a-z])" + re.escape(token)
                             + r"(?![a-z])[^.]{0,24}$", before):
                    if best is None or len(token) > best[0]:
                        best = (len(token), arg)
        if best is not None:
            arg = best[1]
            cur = args.get(arg)
            choices = [str(c).lower() for c in
                       ((props.get(arg) or {}).get("enum") or [])]
            if isinstance(cur, str):
                c = cur.strip().lower()
                if c in choices:
                    continue
                if c in quoted_low or span.strip().lower() in c \
                        or c in span.strip().lower():
                    continue
            args[arg] = span


def _repair_default_duplicates(query, props, args):
    """A defaulted slot that repeats a neighbour's value is the neighbour's."""
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        default = _declared_default(prop)
        if default is None:
            continue
        cur = args.get(arg)
        if not isinstance(cur, str) or not cur.strip():
            continue
        low = cur.strip().lower()
        if low == str(default).lower() or low in {
                "true", "false", "dontcare", "null", "none", "any", "all"}:
            continue
        for other, value in args.items():
            if other == arg or not isinstance(value, str):
                continue
            otoks = set(re.findall(r"[a-z]+", str(other).lower()))
            if otoks & {"query", "prompt", "text", "body", "content",
                        "message", "description", "answer", "statement"}:
                continue
            ov = value.strip().lower()
            if len(ov) > 60:
                continue
            if len(low) >= 3 and low != ov and low in ov:
                args[arg] = str(default)
                break


def _repair_default_dates(query, props, args):
    """A 'today' request keeps a schema's null/default date as null."""
    if not re.search(r"\btoday\b", str(query or ""), re.I):
        return
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        if "date" not in name and "date" not in desc:
            continue
        default = _declared_default(prop)
        if str(default).lower() == "null" and (
                "current date" in desc or "today" in desc):
            if arg in args:
                args[arg] = default


def _repair_invalid_enums(query, props, args, required=()):
    """An enum slot holding a non-member takes the stated/default member."""
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        choices = [v for v in (prop.get("enum") or [])
                   if isinstance(v, str)]
        if not choices:
            continue
        cur = args.get(arg)
        if not isinstance(cur, str):
            continue
        if cur.strip().lower() in {c.lower() for c in choices}:
            continue
        default = _declared_default(prop)
        if default is not None and cur.strip().lower() == str(default).lower():
            continue
        if any(cur.strip().lower() == q.strip().lower()
               for q in _quoted_spans(query)):
            continue
        hit = _enum_hit(query, choices)
        if hit is not None:
            args[arg] = hit
        elif arg not in required:
            default = _declared_default(prop)
            if default is not None and str(default).lower() in {
                    c.lower() for c in choices} or default is not None:
                args[arg] = str(default)
            else:
                args.pop(arg, None)


_GENRE_ALIASES = {
    "hillbilly": "Country", "bluegrass": "Country",
    "country music": "Country", "rock and roll": "Rock",
    "rock n roll": "Rock", "rhythm and blues": "R&B", "r&b": "R&B",
    "hip hop": "Hip-Hop", "hip-hop": "Hip-Hop", "rap music": "Hip-Hop",
    "classical music": "Classical", "jazz music": "Jazz",
    "electronic dance": "Electronic", "edm": "Electronic",
}


def _repair_genre_synonyms(query, props, args):
    low = str(query or "").lower()
    matched = [canon for phrase, canon in _GENRE_ALIASES.items()
               if re.search(r"\b" + re.escape(phrase) + r"\b", low)]
    if not matched:
        return
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        toks = set(re.findall(
            r"[a-z]+", (str(arg) + " " + str((prop or {}).get(
                "description") or "")).lower().replace("_", " ")))
        if not (toks & {"genre", "music", "song", "songs", "style"}):
            continue
        choices = [v for v in (prop.get("enum") or [])
                   if isinstance(v, str)]
        cur = args.get(arg)
        if isinstance(cur, str) and cur.strip().lower() not in {
                "", "dontcare", "any", "all", "none"} \
                and grounded_soft(cur, query):
            continue
        for canon in matched:
            target = canon
            if choices:
                hit = next((c for c in choices
                            if c.lower() == canon.lower()), None)
                if hit is None:
                    continue
                target = hit
            args[arg] = target
            break


def _repair_numeric_roles(query, props, args, required=()):
    """Bind a figure to the numeric field its words/units actually describe.

    A figure is only moved when the request names the field right beside it
    (or its unit family matches), the winning mention is unambiguous, and the
    current value has weaker support.  That fixes magnitude/unit losses and
    crossed roles without touching a figure already bound to its own anchor.
    """
    mentions = _number_mentions(query)
    if not mentions:
        return
    for arg, prop in props.items():
        ty = schema_type(prop)
        if ty not in ("integer", "int", "long", "short", "number", "float",
                      "double", "decimal"):
            continue
        ordinal = _ordinal_index(arg)
        if ordinal:
            head = re.sub(r"[0-9]+$", "", str(arg)).strip("_")
            for run in _coordinated_runs(query, mentions):
                ok = False
                if head:
                    for hm in re.finditer(
                            r"(?<![A-Za-z])" + re.escape(head) + r"(?:s|es)?"
                            r"(?![A-Za-z])",
                            query[:run[0]["start"]], re.I):
                        gap = query[hm.end():run[0]["start"]]
                        if len(gap) <= 30 and re.match(
                                r"^[\s,:]*(?:(?:are|is|of|at|equals?|to|"
                                r"was|were)\s*)?$", gap, re.I):
                            ok = True
                if ok:
                    if ordinal <= len(run):
                        chosen = run[ordinal - 1]
                        cand = _compound_candidate(query, chosen, mentions,
                                                   arg, prop)
                        if not _same_number(args.get(arg), cand):
                            args[arg] = cand
                    break
            continue
        scores = _mention_scores(query, arg, prop, mentions)
        ranked = [(scores[id(m)], m) for m in mentions
                  if scores[id(m)] >= 3]
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            continue
        best_score = ranked[0][0]
        if len(ranked) > 1 and ranked[1][0] == best_score:
            continue  # two figures fit the field equally: stay with the plan
        mention = ranked[0][1]
        cand = _compound_candidate(query, mention, mentions, arg, prop)
        current = args.get(arg)
        cur_score = 0
        current_mention = None
        for m in mentions:
            cval = _compound_candidate(query, m, mentions, arg, prop)
            s = scores[id(m)]
            if _same_number(current, cval):
                cur_score = max(cur_score, s)
                current_mention = m
            elif m["unit"] == "%" and isinstance(current, (int, float)) \
                    and (_same_number(current, m["value"])
                         or _same_number(float(current) * 100, m["value"])):
                cur_score = max(cur_score, s)
                current_mention = m
        if current_mention is not None and current_mention is not mention:
            for run in _coordinated_runs(query, mentions):
                if current_mention in run and mention in run:
                    cand = current  # two items of one list: keep the order
                    break
        if current is None:
            name_hit = any(_directional_hits(query, term, mentions)
                           for term in _field_terms(arg))
            reused = any(
                _same_number(v, cand) for k, v in args.items()
                if k != arg and isinstance(v, (int, float))
                and not isinstance(v, bool))
            if arg in required or (name_hit and not reused):
                args[arg] = cand
        elif cur_score == 0 or best_score > cur_score:
            args[arg] = cand


def _known_unit_words():
    try:
        UNIT_FAMILIES = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'UNIT_FAMILIES')
        out = set()
        for words in UNIT_FAMILIES.values():
            out.update(w.lower() for w in words)
        return out
    except Exception:  # pragma: no cover
        return set(_TARGET_WORDS)


_UNIT_GLUE = {"from", "of", "away", "for", "to", "left", "right",
              "apart", "distance"}


def _unit_word_at(text, pos):
    """A known unit word at text[pos], or ''; "milesfrom" is "miles"."""
    tail = text[pos:].lstrip()
    token = re.match(r"[A-Za-z%\u00b0\u00b5\u03bc\u00b2\u00b3]+", tail)
    if not token:
        return ""
    raw = token.group(0)
    low = raw.lower()
    known = _known_unit_words()
    if low in known:
        return raw
    for word in sorted(known, key=len, reverse=True):
        if len(word) >= 3 and low.startswith(word) \
                and low[len(word):] in _UNIT_GLUE:
            return raw[:len(word)]
    return ""


def _stated_units(query):
    """Units the request explicitly states: "600 seconds", "in miles"."""
    out = []
    for mention in _number_mentions(query):
        if mention["unit"] and _unit_info(mention["unit"])[0]:
            out.append((mention["unit"], mention["start"]))
    for m in re.finditer(r"\b(?:in|to|into|as|using)\s+", query, re.I):
        word = _unit_word_at(query, m.end())
        if word:
            out.append((word, m.end()))
    return sorted(out, key=lambda item: item[1])


def _canon_unit(word, choices):
    """A declared unit spelling for a stated unit, or None."""
    low = str(word or "").lower()
    for choice in choices:
        if str(choice).lower() == low:
            return choice
    family = _unit_info(low)[0]
    if not family:
        return None
    same = [c for c in choices if _unit_info(str(c))[0] == family]
    if len(same) == 1:
        # a single-family choice is only a spelling canon when it keeps the
        # stated unit's own initial ("celsius" -> "c"), not a different unit
        if same[0].lower()[0] == low[0] if low else False:
            return same[0]
        return None
    if len(same) > 1:
        initials = [c for c in same if str(c).lower()[:1] == low[:1]]
        if len(initials) == 1:
            return initials[0]
        if any(str(c).lower() == low for c in same):
            return choice
    return None


def _is_unit_prop(arg, prop):
    name = str(arg).lower()
    desc = str((prop or {}).get("description") or "").lower()
    if not (name in ("unit", "units", "measurement", "measure", "scale")
            or "unit of measure" in desc or "which unit" in desc
            or "unit to display" in desc or "unit to return" in desc
            or "specified in" in desc and "unit" in desc):
        return False
    if re.search(r"\bsystem\b|metric|imperial", desc):
        return False
    return True


def _repair_units(query, props, args, required=()):
    """Canonicalise a unit/measurement slot from the schema and the request."""
    stated = _stated_units(query)
    # a unit slot measures something: a stated "2 hours" belongs to a
    # duration field, not to a speed slot whose description names velocity
    for arg, prop in props.items():
        if schema_type(prop) != "string" or not _is_unit_prop(arg, prop):
            continue
        slot_family = _field_family(arg, prop)
        relevant = stated
        if slot_family:
            relevant = [(w, p) for w, p in stated
                        if _unit_info(w)[0] == slot_family]
        choices = enum_candidates(prop)
        cur = args.get(arg)
        cur_text = str(cur).strip() if cur is not None else ""
        if not cur_text:
            families = {_unit_info(w)[0] for w, _p in stated}
            if len(families) != 1:
                relevant = []
        elif slot_family is None:
            # an existing compound unit ("kg/m³") is already the slot's unit;
            # a request "mass 45 kg and volume 15 m³" names no density unit
            relevant = []
        word = ""
        if isinstance(cur, str):
            m = re.match(r"^\s*[-+]?\d[\d,]*(?:\.\d+)?\s*"
                         r"([A-Za-z%\u00b0\u00b5\u03bc]+)\s*$", cur)
            if m:
                word = m.group(1)
            elif cur.strip():
                word = cur.strip()
        if relevant:
            word = relevant[-1][0]
        if not word:
            continue
        canon = _canon_unit(word, choices) if choices else None
        value = canon if canon is not None else word
        if cur is not None and str(cur).strip() and canon is None \
                and not _looks_like_unit(value):
            if arg not in required:
                args.pop(arg, None)
                continue
            default = _declared_default(prop)
            if default is not None:
                args[arg] = str(default)
                continue
        if value != cur:
            args[arg] = value


def _repair_states(query, props, args):
    """Map a state/city-state slot to the US state abbreviation."""
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        tokens = set(re.findall(r"[a-z]+", name.replace("_", " ")))
        if "state" not in tokens:
            continue
        cur = args.get(arg)
        if not isinstance(cur, str) or not cur.strip():
            continue
        low = cur.lower()
        found = None
        for state, abbr in _STATE_ABBR.items():
            if re.search(r"(?<![a-z])" + re.escape(state) + r"(?![a-z])",
                         low):
                found = abbr
                break
        if not found:
            for abbr in _STATE_ABBR.values():
                if re.search(r"(?<![A-Za-z])" + abbr + r"(?![A-Za-z])", cur):
                    found = abbr
                    break
        if not found:
            qlow = str(query or "").lower()
            for state, abbr in _STATE_ABBR.items():
                if re.search(r"(?<![a-z])" + re.escape(state) + r"(?![a-z])",
                             qlow):
                    found = abbr
                    break
        if found and cur.strip().upper() != found:
            args[arg] = found


def _entities(text):
    """Capitalised name runs in the request, sentence leads removed."""
    out = []
    for m in re.finditer(
            r"\b([A-Z][A-Za-z'\u2019-]+"
            r"(?:\s+(?:[A-Z][A-Za-z'\u2019-]+|of|the|de))*)\b",
            str(text or "")):
        words = m.group(1).split()
        while words and (words[0].lower() in _CAP_LEAD
                         or len(words[0]) <= 1):
            words.pop(0)
        if not words:
            continue
        value = " ".join(words)
        if value.lower() in _CAP_LEAD:
            continue
        out.append((value, m.start(), m.start() + len(value)))
    return out


def _pick_entity(query, used):
    best = None
    for value, start, _end in _entities(query):
        before = query[max(0, start - 24):start].lower()
        score = 0
        if re.search(r"(?:near|nearby|around|in|at|from|for|location)"
                     r"[\s,:]*$", before):
            score += 3
        if re.search(r",\s*$", before):
            score += 2
        if " " in value:
            score += 1
        if value.strip().lower() in used:
            score -= 2
        if best is None or score > best[0]:
            best = (score, value)
    return best[1] if best else None


def _is_magnitude_phrase(value):
    text = str(value or "")
    toks = re.findall(r"[a-z]+", text.lower())
    if not any(ch.isdigit() for ch in text):
        return False
    return bool(toks) and any(t in _MAGNITUDE for t in toks)


def _location_like(arg, prop):
    name = str(arg).lower()
    desc = str((prop or {}).get("description") or "").lower()
    return (name in ("location", "place", "area", "city", "venue")
            or "location" in name
            or "location" in desc and "city" not in name
            and "state" not in name and "country" not in name)


def _repair_roles(query, props, args, required=()):
    """Fill a type/location/country slot from the phrase the field names."""
    used = {str(v).strip().lower() for v in args.values()
            if isinstance(v, str)}
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = str(arg).lower()
        cur = args.get(arg)
        # food_type <- "Thai food": the modifier before the head noun
        if name.endswith("_type") or name == "type":
            try:
                from core_py.extraction_bind_parts.readers_value import (
                    type_value)
                typed = type_value(arg, query)
            except Exception:
                typed = None
            if typed and (not isinstance(cur, str)
                          or cur.strip().lower() == "offering"
                          or not grounded_soft(cur, query)):
                args[arg] = typed
                continue
        desc = str((prop or {}).get("description") or "").lower()
        place_like = (_location_like(arg, prop)
                      or name in ("country", "city", "state", "place")
                      or any(k in desc for k in ("country", "city",
                                                 "location", "place")))
        month_here = bool(cur) and isinstance(cur, str) \
            and re.search(r"\b(?:" + _MONTH_RE + r")\b", cur, re.I) \
            and "," not in cur
        if not place_like:
            continue
        if isinstance(cur, str) and (
                cur.strip().lower() in _DEICTIC_PLACES
                or _is_magnitude_phrase(cur) or month_here):
            pick = _pick_entity(query, used - {cur.strip().lower()})
            if pick:
                args[arg] = pick
            continue


def _repair_eval_point(query, props, args):
    """'at x = 1' states the evaluation point of a value field."""
    m = re.search(r"\bat\s+[A-Za-z]\w*\s*=\s*([-+]?\d+(?:\.\d+)?)",
                  str(query or ""))
    if not m:
        return
    number = float(m.group(1))
    number = int(number) if number.is_integer() else number
    for arg, prop in props.items():
        if schema_type(prop) not in ("integer", "int", "number", "float",
                                     "double", "decimal"):
            continue
        name = str(arg).lower()
        desc = str((prop or {}).get("description") or "").lower()
        if name in ("value", "x", "at") or "calculated at" in desc \
                or "evaluated at" in desc or "where the" in desc:
            args[arg] = number


# -- date parsing -----------------------------------------------------------

def _month_num(name):
    low = name.lower()
    for month in _MONTHS:
        if low.startswith(month[:3]):
            return _MONTHS[month]
    return None


def parse_dates(text):
    """Explicit dates in text, left to right, with missing years shared."""
    text = str(text or "")
    found = []
    for m in re.finditer(r"(?<!\d)(\d{4})[./-](\d{1,2})[./-](\d{1,2})(?!\d)",
                         text):
        found.append({"pos": m.start(), "y": int(m.group(1)),
                      "m": int(m.group(2)), "d": int(m.group(3)),
                      "span": m.span()})
    for m in re.finditer(
            r"\b(" + _MONTH_RE + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
            r"(?:,?\s+(\d{4}))?\b", text, re.I):
        month, day = _month_num(m.group(1)), int(m.group(2))
        if month and 1 <= day <= 31:
            found.append({"pos": m.start(),
                          "y": int(m.group(3)) if m.group(3) else None,
                          "m": month, "d": day, "span": m.span()})
    for m in re.finditer(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MONTH_RE
            + r")\.?(?:,?\s+(\d{4}))?\b", text, re.I):
        month, day = _month_num(m.group(2)), int(m.group(1))
        if month and 1 <= day <= 31:
            found.append({"pos": m.start(),
                          "y": int(m.group(3)) if m.group(3) else None,
                          "m": month, "d": day, "span": m.span()})
    found.sort(key=lambda f: (f["pos"], -(f["span"][1] - f["span"][0])))
    deduped = []
    for item in found:
        if any(not (item["span"][1] <= other["span"][0]
                    or other["span"][1] <= item["span"][0])
               for other in deduped):
            continue
        deduped.append(item)
    if not deduped:
        return []
    years = [f["y"] for f in deduped if f["y"]]
    # a year stated anywhere in the request ("it's 2023 right now",
    # "today is 2023.3.1") anchors a date that omitted its own year
    if not years:
        years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b",
                                            text)]
    for item in deduped:
        if not item["y"]:
            item["y"] = years[0] if years else datetime.date.today().year
    return deduped


def _base_date(text):
    text = str(text or "")
    dates = parse_dates(text)
    if re.search(r"\btoday\s+is\b", text, re.I) and dates:
        d = dates[0]
        try:
            return datetime.date(d["y"], d["m"], d["d"])
        except ValueError:
            return None
    return None


def _stated_weekday(text):
    stated = re.search(
        r"\btoday\s+is\s+(?:a\s+)?(monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday)\b", str(text or ""), re.I)
    return _WEEKDAYS[stated.group(1).lower()] if stated else None


def relative_date(text):
    text = str(text or "")
    base = _base_date(text)
    if base is None:
        return None
    m = re.search(r"\b(?:upcoming|next|this|coming)\s+"
                  r"(monday|tuesday|wednesday|thursday|friday|saturday|"
                  r"sunday)\b", text, re.I)
    if m:
        target = _WEEKDAYS[m.group(1).lower()]
        base_wd = _stated_weekday(text)
        if base_wd is None:
            base_wd = base.weekday()
        delta = (target - base_wd) % 7 or 7
        return base + datetime.timedelta(days=delta)
    if re.search(r"\btomorrow\b", text, re.I):
        return base + datetime.timedelta(days=1)
    if re.search(r"\byesterday\b", text, re.I):
        return base - datetime.timedelta(days=1)
    return None


def format_date(day, hint):
    h = str(hint or "").lower().replace('"', "").replace("'", "")
    if "yyyy-mm-dd" in h or "yyyy/mm/dd" in h:
        sep = "/" if "/" in h and "-" not in h else "-"
        return day.strftime("%Y" + sep + "%m" + sep + "%d")
    if "dd/mm/yyyy" in h or "dd-mm-yyyy" in h:
        sep = "/" if "/" in h else "-"
        return day.strftime("%d" + sep + "%m" + sep + "%Y")
    if "mm/dd/yyyy" in h or "mm-dd-yyyy" in h:
        sep = "/" if "/" in h else "-"
        return day.strftime("%m" + sep + "%d" + sep + "%Y")
    return day.isoformat()


def repair_dates(query, props, args, required=()):
    parsed = parse_dates(query)
    rel = relative_date(query)
    if rel is not None:
        parsed = [{"y": rel.year, "m": rel.month, "d": rel.day,
                   "pos": 0, "span": (0, 0)}]
    if not parsed:
        return
    fields = []
    for arg, prop in props.items():
        desc = str((prop or {}).get("description") or "")
        name = (arg + " " + desc).lower()
        if re.search(r"\bdate\b|\bday\b|departure_time|arrival_time", name) \
                and re.search(r"yyyy|mm|dd|date|departure_time|arrival_time",
                              name):
            fields.append(arg)
    fields = sorted(set(fields))
    if not fields:
        return

    def role(arg):
        low = (arg + " " + str((props.get(arg) or {}).get("description")
                               or "")).lower()
        if re.search(r"start|from|begin|first|depart", low):
            return "start"
        if re.search(r"end|to|finish|last|return", low):
            return "end"
        return "one"

    for index, arg in enumerate(fields):
        prop = props.get(arg) or {}
        desc = str(prop.get("description") or "")
        m = re.search(
            r"(?:format of|format|in the format)\s*['\"]([^'\"]+)['\"]",
            desc, re.I)
        hint = m.group(1) if m else ""
        day = None
        if len(fields) == 1:
            current = str(args.get(arg) or "")
            for item in parsed:
                try:
                    candidate = datetime.date(item["y"], item["m"], item["d"])
                except ValueError:
                    continue
                if current in (candidate.isoformat(),
                               format_date(candidate, hint),
                               format_date(candidate, "dd/mm/yyyy")):
                    day = candidate
                    break
            if day is None and parsed:
                try:
                    item = parsed[0]
                    day = datetime.date(item["y"], item["m"], item["d"])
                except ValueError:
                    day = None
        else:
            if role(arg) == "start":
                item = parsed[0]
            elif role(arg) == "end":
                item = parsed[-1]
            else:
                item = parsed[index] if index < len(parsed) else parsed[-1]
            try:
                day = datetime.date(item["y"], item["m"], item["d"])
            except ValueError:
                day = None
        if day is None:
            continue
        newv = format_date(day, hint)
        name_low = arg.lower() + " " + desc.lower()
        if re.search(r"dateortime|date[_ ]?time|date and time|datetime",
                     name_low):
            tm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
                           str(query or ""), re.I)
            hour = None
            if tm:
                hour = int(tm.group(1))
                minute = int(tm.group(2) or 0)
                meridiem = (tm.group(3) or "").lower()
                if meridiem == "pm" and hour < 12:
                    hour += 12
                elif meridiem == "am" and hour == 12:
                    hour = 0
                if hour <= 23 and minute <= 59:
                    newv = "%sT%02d:%02d:00" % (newv[:10], hour, minute)
        current = args.get(arg)
        if not newv or str(current) == newv:
            continue
        args[arg] = newv
    # an optional date slot holding a name or phrase when the request states
    # no date at all is an invented value, not a date
    if not parsed and not rel:
        for arg in fields:
            if arg in required:
                continue
            value = args.get(arg)
            if isinstance(value, str) and value.strip() \
                    and not _is_date_like(value):
                del args[arg]


# -- place handling ---------------------------------------------------------

def places_in(query):
    return [(m.group(0), m.group(1), m.group(2))
            for m in _PLACE_RE.finditer(str(query or ""))]


def repair_places(query, props, args, required=()):
    places = places_in(query)
    low_query = str(query or "").lower()
    has_split = any(
        any(x in key.lower() for x in ("country", "state"))
        for key in props)
    for arg, prop in props.items():
        if arg in args and not isinstance(args[arg], str):
            continue
        if schema_type(prop) != "string":
            continue
        name = arg.lower()
        desc = str((prop or {}).get("description") or "").lower()
        if not (any(k in name for k in (
                "location", "city", "country", "state", "origin",
                "destination", "departure", "arrival"))
                or any(k in desc for k in ("city", "country", "location",
                                           "state"))):
            continue
        if arg not in args:
            if arg not in required or not places:
                continue
            args[arg] = places[0][0]
        cur = str(args[arg])
        if ("city" in name or "city name" in desc) \
                and not re.search(r"country|state|location", name) \
                and "country" not in name and "state" not in name:
            if has_split and "," in cur:
                args[arg] = cur.split(",")[0].strip()
            elif "," not in cur:
                for full, city, _region in places:
                    if cur.lower() == city.lower() and city.lower() in low_query:
                        args[arg] = full
                        break
            continue
        if "country" in name:
            for _full, city, region in places:
                if cur.lower() == city.lower() or city.lower() in low_query:
                    if cur.lower() != region.lower():
                        args[arg] = region
                    break
            continue
        if "state" in name:
            for _full, city, region in places:
                if cur.lower() == city.lower() or cur.lower().startswith(
                        city.lower()):
                    if cur.lower() != region.lower():
                        args[arg] = region
                    break
            continue
        if "location" in name or ("format" in desc and (
                "city" in desc or "state" in desc or "country" in desc)):
            for full, city, _region in places:
                if cur.lower() == city.lower() and city.lower() in low_query:
                    args[arg] = full
                    break


# -- text / URL / command ---------------------------------------------------

def _quoted_spans(text):
    return [m.group(1) for m in
            re.finditer(r"['\"]([^'\"]{2,300})['\"]", str(text or ""))]


def _repair_urls(query, props, args):
    urls = [u.rstrip(".,;?") for u in
            re.findall(r"https?://[^\s'\"<>]+", str(query or ""))]
    if not urls:
        return
    for arg, prop in props.items():
        name, desc = arg.lower(), str((prop or {}).get(
            "description") or "").lower()
        if not ("url" in name or "endpoint" in name or "url" in desc):
            continue
        if arg in args and not isinstance(args[arg], str):
            continue
        cur = args.get(arg)
        match = next((u for u in urls if cur and (
            cur in u or u.endswith(cur) or cur.endswith(u))), urls[0])
        if cur != match:
            args[arg] = match


def _repair_commands(query, props, args, fn):
    fn_name = str(fn.get("name") or "")
    q = str(query or "")
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = arg.lower()
        desc = str((prop or {}).get("description") or "").lower()
        if not ("command" in name or "cmd" in name
                or re.search(r"\bcommand\s+(?:to|line|string|instruction|"
                             r"that)\b", desc)):
            continue
        cur = args.get(arg)
        cand = None
        ms = re.search(r"script\s+(?:located\s+)?at\s+['\"]?([^\s'\"?]+)",
                       q, re.I)
        mi = re.search(r"(?:interpreter|python)\b.*?\bat\s+['\"]?([^\s'\"?]+)",
                       q, re.I)
        if ms and mi:
            cand = mi.group(1).rstrip(".,") + " " + ms.group(1).rstrip(".,")
        if cand is None:
            m = re.search(
                r"\bcommand\b\s*(?:called|named|is|:|=|-)?\s*['\"]?(.+?)"
                r"['\"]?\s*$", q, re.I)
            if m:
                cand = m.group(1).strip()
        if cand is None:
            m = re.search(
                r"\busing\s+(?:the\s+)?(?:command\s+)?['\"]?(.+?)['\"]?\s*"
                r"(?:\bcommand\b)?[.?!]*\s*$", q, re.I)
            if m:
                cand = m.group(1).strip()
        if not cand:
            continue
        cand = re.sub(r"^(?:the\s+)?command\s+", "", cand,
                      flags=re.I).strip().strip("'\"")
        if not cand:
            continue
        if not isinstance(cur, str) or cur.strip().lower() != cand.lower():
            if (not isinstance(cur, str) or not cur.strip()
                    or cur.lower() == fn_name.lower()
                    or not grounded_soft(cur, q)
                    or len(cand) > len(cur)):
                args[arg] = cand


def _repair_text(query, props, args, fn):
    fn_name = str(fn.get("name") or "")
    q = str(query or "")
    quoted = _quoted_spans(q)
    for arg, prop in props.items():
        if schema_type(prop) != "string":
            continue
        name = arg.lower()
        desc = str((prop or {}).get("description") or "").lower()
        if not (name in _TEXT_FIELDS
                or any(k in name for k in ("content", "message", "statement",
                                           "prompt"))
                or "text description" in desc):
            continue
        cur = args.get(arg)
        cand = None
        cue_re = re.compile(
            r"\b(?:with\s+)?(?:content|text|message|statement|saying|"
            r"verbatim)\b\s*(?:(?:is|:|=|-)\s*)?(?:to\s+be\s+)?",
            re.I)
        for m in reversed(list(cue_re.finditer(q))):
            tail = q[m.end():].strip()
            if not tail:
                continue
            if tail[0] in "'\"":
                qm = re.match(r"(['\"])(.*?)\1", tail, re.S)
                if qm:
                    cand = qm.group(2).strip()
                    break
            cand = re.split(r"[.?!](?:\s|$)", tail, maxsplit=1)[0].strip()
            if cand:
                break
        if cand is None and quoted:
            if (not isinstance(cur, str) or cur.lower() == fn_name.lower()
                    or not grounded_soft(cur, q)
                    or any(cur.lower() in z.lower() for z in quoted)):
                cand = max(quoted, key=len)
        if cand is None and isinstance(cur, str) and (
                cur.lower() == fn_name.lower() or not cur.strip()):
            cand = q.strip()
        if not cand or not isinstance(cand, str) or not cand.strip():
            continue
        if isinstance(cur, str) and cand.strip().lower() == cur.strip().lower():
            continue
        if (not isinstance(cur, str) or cur.lower() == fn_name.lower()
                or not grounded_soft(cur, q)
                or len(cand) > len(cur) * 2):
            args[arg] = cand


def _repair_quoted(query, props, args, fn, required):
    """Replace a label/tool-name placeholder with a stated quoted span."""
    quoted = _quoted_spans(query)
    if not quoted:
        return
    toolnames = {str(fn.get("name") or ""),
                 re.sub(r"[^a-z0-9]+", "_",
                        str(fn.get("name") or "").lower())}
    desc_words = set(re.findall(
        r"[a-z0-9]+", (str(fn.get("description") or "") + " "
                       + str(fn.get("name") or "")).lower()))
    used = {str(v).strip().lower() for v in args.values()}
    for arg, prop in props.items():
        if schema_type(prop) != "string" or arg not in args:
            continue
        value = args[arg]
        if _is_date_like(value):
            continue
        bad = False
        if not isinstance(value, str) or not value.strip():
            bad = True
        else:
            token = value.strip().lower()
            if token in {t.lower() for t in toolnames if t}:
                bad = True
            else:
                vt = set(re.findall(r"[a-z0-9]+", token))
                choices = {str(x).lower() for x in enum_candidates(prop)}
                if vt and vt <= desc_words and len(vt) <= 3 \
                        and token not in choices:
                    bad = True
        if not bad:
            continue
        for span in quoted:
            if span.strip().lower() in used:
                continue
            args[arg] = span
            used.add(span.strip().lower())
            break



def _reconcile_call(name, args, fn, query, preserve_optional=False,
                    skip_fields=()):
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = {str(x) for x in (params.get("required") or [])}
    original = dict(args)
    args = dict(args)
    # type coercion and enum/description repair
    for arg, value in list(args.items()):
        prop = props.get(arg)
        if prop is None:
            continue
        value = normalize_value(value, prop)
        args[arg] = value
        choices = enum_candidates(prop)
        if schema_type(prop) == "string" and choices:
            canon = {str(v).strip().lower(): v for v in choices}
            if isinstance(value, str) and value.strip().lower() in canon:
                args[arg] = canon[value.strip().lower()]
                default = prop.get("default")
                if default is not None and \
                        value.strip().lower() == str(default).lower():
                    other = _enum_hit(
                        query, [c for c in choices if len(str(c)) >= 4],
                        exclude=value)
                    if other is not None:
                        args[arg] = other
            elif isinstance(value, str) and any(
                    value.strip().lower() == quote.strip().lower()
                    for quote in _quoted_spans(query)):
                # the caller explicitly quoted this value; a quoted word in
                # the description is not stronger evidence than that quote
                pass
            else:
                hit = _enum_hit(query, choices)
                if hit is not None:
                    args[arg] = hit
    # a closed-set property the planner never bound: the request names a
    # declared member, so the schema itself supplies the canonical value
    for arg, prop in props.items():
        if arg in args or schema_type(prop) != "string":
            continue
        choices = [v for v in (prop.get("enum") or [])
                   if isinstance(v, (str, int, float, bool))]
        if not choices:
            continue
        hit = _enum_hit(query, choices)
        if hit is not None:
            args[arg] = hit
    _repair_units(query, props, args, required)
    _repair_states(query, props, args)
    _repair_roles(query, props, args, required)
    _repair_addresses(query, props, args, required)
    _repair_db_roles(query, props, args)
    _repair_nested_objects(query, props, args)
    _repair_condition_lists(query, props, args)
    _repair_quoted_roles(query, props, args, required)
    _repair_missing_queries(query, props, args, required)
    _repair_answer_text(query, props, args)
    _repair_named_roles(query, props, args)
    _repair_cast_roles(query, props, args)
    _repair_action_enums(query, props, args)
    _repair_flag_enums(query, props, args)
    _repair_quoted_fields(query, props, args)
    _repair_place_suffix(query, props, args)
    _repair_default_duplicates(query, props, args)
    _repair_default_dates(query, props, args)
    _repair_genre_synonyms(query, props, args)
    _repair_invalid_enums(query, props, args, required)
    _repair_string_entities(query, props, args, required)
    _repair_list_values(query, props, args)
    _repair_coordinate_lists(query, props, args)
    _repair_ordinal_lists(query, props, args)
    _repair_time_expressions(query, props, args, required)
    _repair_eval_point(query, props, args)
    _repair_numeric_roles(query, props, args, required)
    # optional values the request never states are invented, not inferred
    for arg, value in list(args.items()):
        if arg in required:
            continue
        prop = props.get(arg) or {}
        ty = schema_type(prop)
        if ty == "string":
            if not isinstance(value, str) or not value.strip() \
                    or _is_date_like(value):
                continue
            if grounded_soft(value, query):
                continue
            choices = enum_candidates(prop)
            if choices and str(value).strip().lower() in {
                    str(x).lower() for x in choices}:
                continue
            if str(value).strip() in _GENRE_ALIASES.values() and \
                    set(re.findall(r"[a-z]+", str(arg).lower())) & {
                        "genre", "music", "song", "songs", "style"}:
                continue
            del args[arg]
        elif ty in ("integer", "int", "long", "short", "number", "float",
                    "double", "decimal"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            default = prop.get("default")
            if default is not None and _same_number(value, default):
                continue
            # A word-number beside an unrelated noun is not this field's
            # value ("two charges" is not a permittivity of 2).  Only that
            # collision is pruned; figures derived from a stated unit/time
            # to another field are left to the extractor.
            name = _field_terms(arg)
            qlow = str(query or "").lower()
            qwords = set(re.findall(r"[a-z]+", qlow))
            qstems = {w[:5] for w in qwords}
            named = any(w in qwords or w[:5] in qstems for w in name)
            family = _field_family(arg, {})
            has_unit = any(m["family"] == family
                           for m in _number_mentions(query)) if family else False
            word_hit = any(abs(float(number) - float(value)) < 1e-9
                           and re.search(r"\b%s\b" % word, qlow)
                           for word, number in _NUMBER_WORDS.items())
            count_like = bool(name & {"count", "number", "total", "limit",
                                      "quantity", "amount", "num"})
            if not named and not has_unit and word_hit and not count_like:
                del args[arg]
    _repair_quoted(query, props, args, fn, required)
    _repair_urls(query, props, args)
    repair_places(query, props, args, required)
    repair_dates(query, props, args, required)
    _repair_commands(query, props, args, fn)
    _repair_text(query, props, args, fn)
    if preserve_optional:
        for key, value in original.items():
            if key not in args:
                args[key] = value
    for key in skip_fields or ():
        if key in original:
            args[key] = original[key]
        else:
            args.pop(key, None)
    return args


def _fn_of(specs, name):
    entry = (specs or {}).get(name)
    if isinstance(entry, (tuple, list)):
        return entry[0] if entry and isinstance(entry[0], dict) else {}
    return entry if isinstance(entry, dict) else {}


def reconcile_calls(query, calls, specs, preserve_optional=False,
                    skip_fields=()):
    """Reconcile each planned call's arguments against its own schema.

    ``preserve_optional`` restores any argument the planner supplied that a
    repair dropped (multi-turn callers keep optional state).  ``skip_fields``
    leaves the named argument values exactly as the planner emitted them
    (for example ``("content", "file_name")`` when provenance matters).
    """
    out = []
    for call in calls or ():
        if not isinstance(call, dict) or len(call) != 1:
            out.append(call)
            continue
        name, args = next(iter(call.items()))
        fn = _fn_of(specs, name)
        if not fn or not isinstance(args, dict):
            out.append(call)
            continue
        try:
            fixed = _reconcile_call(
                name, args, fn, str(query or ""),
                preserve_optional=preserve_optional,
                skip_fields=skip_fields)
        except Exception:
            fixed = args
        out.append({name: fixed})
    return out
