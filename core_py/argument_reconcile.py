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
_DEICTIC_PLACES = {
    "nearby", "near me", "near here", "around me", "around here",
    "here", "there", "local", "my location", "my area",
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
        from organ.call_binder import field_family, unit_family, wants_fraction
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
        from organ.call_binder import UNIT_FAMILIES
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


def _repair_units(query, props, args):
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
        if not ("command" in name or "command" in desc or "cmd" in name):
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



def _reconcile_call(name, args, fn, query):
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = {str(x) for x in (params.get("required") or [])}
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
            elif isinstance(value, str) and any(
                    value.strip().lower() == quote.strip().lower()
                    for quote in _quoted_spans(query)):
                # the caller explicitly quoted this value; a quoted word in
                # the description is not stronger evidence than that quote
                pass
            else:
                hit = next((v for v in choices if re.search(
                    r"(?<![\w])%s(?![\w])" % re.escape(str(v)), query,
                    re.I)), None)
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
        hit = next((v for v in choices if re.search(
            r"(?<![\w])%s(?![\w])" % re.escape(str(v)), query, re.I)),
            None)
        if hit is not None:
            args[arg] = hit
    _repair_units(query, props, args)
    _repair_states(query, props, args)
    _repair_roles(query, props, args, required)
    _repair_db_roles(query, props, args)
    _repair_nested_objects(query, props, args)
    _repair_condition_lists(query, props, args)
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
    return args


def _fn_of(specs, name):
    entry = (specs or {}).get(name)
    if isinstance(entry, (tuple, list)):
        return entry[0] if entry and isinstance(entry[0], dict) else {}
    return entry if isinstance(entry, dict) else {}


def reconcile_calls(query, calls, specs):
    """Reconcile each planned call's arguments against its own schema."""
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
            fixed = _reconcile_call(name, args, fn, str(query or ""))
        except Exception:
            fixed = args
        out.append({name: fixed})
    return out
