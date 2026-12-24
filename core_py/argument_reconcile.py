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
        if re.search(r"(?<![\w.])%s(?![\w])" % re.escape(s), q):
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
    # optional values the request never states are invented, not inferred
    for arg, value in list(args.items()):
        if arg in required:
            continue
        prop = props.get(arg) or {}
        if schema_type(prop) != "string" or not isinstance(value, str) \
                or not value.strip() or _is_date_like(value):
            continue
        if grounded_soft(value, query):
            continue
        choices = enum_candidates(prop)
        if choices and str(value).strip().lower() in {
                str(x).lower() for x in choices}:
            continue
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
