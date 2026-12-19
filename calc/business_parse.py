"""Reading a question and a table: words to an operation, csv to rows, and the checks between them."""
import business_vocab  # noqa: F401  (bootstrap: path/import setup)
from business_vocab import COST_BASE_WORDS, CSV_RE, FILLER, GROUPS, METRICS, METRIC_WORDS, MONTHS, MONTH_RE, RELATIVE, ROLES, SOURCE_RE
from decimal import Decimal, getcontext, ROUND_HALF_UP
import calendar
import csv
import datetime
import os
import re



def normalize(text):
    """Lowercase, punctuation to space, and the question framing removed."""
    out = " " + (text or "").lower() + " "
    out = re.sub(r"[?.!,;:'\"()\[\]]", " ", out)
    out = re.sub(r"\s+", " ", out)
    for pattern in (r"^ what s ", r"^ whats ", r"^ what is ", r"^ tell me ",
                    r"^ show me ", r"^ give me ", r"^ please "):
        out = re.sub(pattern, " ", out)
    return re.sub(r"\s+", " ", out).strip()


def tokens(text):
    return [t for t in re.split(r"\s+", text) if t]


def read_source(rest):
    """A table named in the words, so several tables can be told apart.

    Only a name followed by the word for a table counts, so ``the roi of the
    sales`` still names an operation and ``the roi in the sales table`` names a
    file. The two are easy to confuse and they mean different things.
    """
    for pattern in (SOURCE_RE, CSV_RE):
        found = re.search(pattern, rest)
        if found:
            name = found.group(1)
            if name.endswith(".csv"):
                name = name[:-4]
            return name, rest[:found.start()] + " " + rest[found.end():]
    return None, rest


def read(question):
    """The operation the words name, or a refusal naming what stopped it.

    Returns ``(query, refusal)``. ``query`` is None when the words name nothing
    the catalogue can do, and ``refusal`` then holds every word it could not
    place, so the next turn can fix the words rather than guess.
    """
    raw = (question or "").strip()
    if not raw:
        return None, {"words": [], "asked": raw, "why": "there is no question"}

    rest = " %s " % normalize(raw)
    query = {"asked": raw, "metric": None, "group": None, "cost_base": None,
             "first": None, "last": None, "year": None, "label": None,
             "start": None, "end": None, "filter": None, "currency": "",
             "growth_of": None, "avg_of": None, "cum_of": None,
             "pct": None, "target": None, "cash": None, "identity": None}

    query["source"], rest = read_source(rest)

    for pattern, name in COST_BASE_WORDS:
        found = re.search(pattern, rest)
        if found:
            query["cost_base"] = name
            rest = rest[:found.start()] + " " + rest[found.end():]

    def _take_amount(patterns, slot):
        nonlocal rest
        for pat in patterns:
            m = re.search(pat, raw.lower())
            if not m:
                continue
            amt = Decimal(m.group(1).replace(",", ""))
            if m.group(2) == "k":
                amt *= 1000
            elif m.group(2) == "m":
                amt *= 1000000
            query[slot] = amt
            span = normalize(m.group(0))
            if span and span in rest:
                rest = rest.replace(span, " ", 1)
            if slot == "cash":
                rest = re.sub(r"\bcash\b", " ", rest, count=1)
            else:
                for tok in span.split():
                    rest = re.sub(r"\b%s\b" % re.escape(tok), " ", rest, count=1)
            return True
        return False

    _take_amount([r"\btarget\s+(?:of\s+)?\$?\s*([\d][\d,]*(?:\.\d+)?)\s*([km])?\b",
                  r"\bagainst\s+\$?\s*([\d][\d,]*(?:\.\d+)?)\s*([km])?\b"],
                 "target")
    _take_amount([r"\brunway\s+(?:on|with)\s+\$?\s*([\d][\d,]*(?:\.\d+)?)\s*([km])?\b",
                  r"\bcash\s+(?:of\s+)?\$?\s*([\d][\d,]*(?:\.\d+)?)\s*([km])?\b"],
                 "cash")

    for _pat, _cur in ((r"\$", "$"), (r"\busd\b", "USD"),
                       (r"\beur\b", "EUR"), (r"\bgbp\b", "GBP")):
        _cm = re.search(_pat, rest)
        if _cm:
            query["currency"] = _cur
            rest = rest[:_cm.start()] + " " + rest[_cm.end():]
            break

    # growth is a pre-pass: "revenue growth" names a base and an operation,
    # and letting both words reach the metric loop would read as two
    # operations. The base defaults to revenue; profit/expenses words name
    # their own base. The trailing "rate" of "growth rate" is consumed too.
    _gm = re.search(r"\bgrowth\b", rest)
    if _gm:
        _base = "revenue"
        for _pat, _b in ((r"\bprofit\b", "profit"),
                         (r"\bexpenses?\b|\bcosts?\b", "expenses"),
                         (r"\b(revenues?|sales|gains?|income|turnover)\b", "revenue")):
            _bm = re.search(_pat, rest)
            if _bm:
                _base = _b
                rest = rest[:_bm.start()] + " " + rest[_bm.end():]
                break
        _gm = re.search(r"\bgrowth\b", rest)
        if _gm:
            rest = rest[:_gm.start()] + " " + rest[_gm.end():]
        rest = re.sub(r"\brate\b", " ", rest, count=1)
        query["metric"] = "growth"
        query["growth_of"] = _base

    _pm = re.search(r"\bp(\d{1,2})\b|\b(\d{1,2})(?:st|nd|rd|th)?\s+percentile\b", rest)
    if _pm:
        query["pct"] = int(_pm.group(1) or _pm.group(2))
        rest = rest[:_pm.start()] + " " + rest[_pm.end():]
    elif re.search(r"\bpercentile\b", rest):
        query["pct"] = 90
        rest = re.sub(r"\bpercentile\b", " ", rest, count=1)

    if query["metric"] is None and (re.search(r"\bmedian\b", rest)
                                    or query.get("pct") is not None):
        _mm = re.search(r"\bmedian\b", rest)
        if _mm:
            query["metric"] = "median"
            rest = rest[:_mm.start()] + " " + rest[_mm.end():]
        else:
            query["metric"] = "percentile"
        for _pat in (r"\b(revenues?|sales|gains?|income|turnover)\b",
                     r"\bprofit\b", r"\bexpenses?\b|\bcosts?\b"):
            _bm = re.search(_pat, rest)
            if _bm:
                rest = rest[:_bm.start()] + " " + rest[_bm.end():]
                break

    for _word, _slot, _mname in ((r"\baverage\b|\bavg\b|\bmean\b", "avg_of", "average"),
                                 (r"\bcumulative\b", "cum_of", "cumulative")):
        if query["metric"] is not None:
            break
        if not re.search(_word, rest):
            continue
        if _mname == "average" and re.search(r"\bnet\s+price\b", rest):
            continue
        _base = "revenue"
        for _pat, _b in ((r"\bprofit\b", "profit"),
                         (r"\bexpenses?\b|\bcosts?\b", "expenses"),
                         (r"\b(revenues?|sales|gains?|income|turnover)\b", "revenue")):
            _bm = re.search(_pat, rest)
            if _bm:
                _base = _b
                rest = rest[:_bm.start()] + " " + rest[_bm.end():]
                break
        _wm = re.search(_word, rest)
        if _wm:
            rest = rest[:_wm.start()] + " " + rest[_wm.end():]
        query["metric"] = _mname
        query[_slot] = _base

    named = []
    for pattern, name in METRIC_WORDS:
        while True:
            found = re.search(pattern, rest)
            if not found:
                break
            before = rest[:found.start()]
            # "the roi of the sales" names one operation: the noun after "of"
            # says which data, not a second thing to compute.
            describes = re.search(
                r"\b(?:of|on)\s+(?:the\s+|our\s+|my\s+|their\s+)?$", before)
            rest = rest[:found.start()] + " " + rest[found.end():]
            if not describes:
                named.append(name)
    if query["metric"] in ("growth", "average", "cumulative") and named:
        return None, {"words": named, "asked": raw,
                      "why": "two operations were named, so say which: "
                             + ", ".join(sorted(METRICS))}
    if named:
        distinct = list(dict.fromkeys(named))
        if len(distinct) > 1:
            return None, {"words": distinct, "asked": raw,
                          "why": "two operations were named, so say which: "
                                 + ", ".join(sorted(METRICS))}
        query["metric"] = distinct[0]

    found = re.search(r"\b(?:per|by|each|split\s+by|grouped\s+by)\s+([a-z]+)",
                      rest)
    if found:
        word = found.group(1)
        role = None
        for name in GROUPS:
            if word in ROLES[name]:
                role = name
                break
        if role is None:
            return None, {"words": [word], "asked": raw,
                          "why": "that is not a column to split by; the "
                                 "catalogue groups by " + ", ".join(GROUPS)}
        query["group"] = role
        rest = rest[:found.start()] + " " + rest[found.end():]

    window, rest, why = read_window(rest)
    if why:
        return None, {"words": [], "asked": raw, "why": why}
    query.update(window)

    _fm = re.search(r"\bfor\s+(client|campaign|region|product)\s+"
                    r"([a-z0-9][a-z0-9_-]*)\b", rest)
    _frole = _fval = None
    if _fm:
        _frole, _fval = _fm.group(1), _fm.group(2)
    else:
        _fm = re.search(r"\bfor\s+([a-z0-9][a-z0-9_-]*)\b", rest)
        if _fm and _fm.group(1) not in FILLER and _fm.group(1) not in MONTHS:
            _fval = _fm.group(1)
    if _fm and _fval:
        query["filter"] = {"role": _frole, "value": _fval}
        rest = rest[:_fm.start()] + " " + rest[_fm.end():]

    unknown = [w for w in tokens(rest) if w not in FILLER and w]
    if unknown:
        return None, {"words": unknown, "asked": raw,
                      "why": "those words name no column and no operation"}
    if query["metric"] is None and query.get("pct") is not None:
        query["metric"] = "percentile"
    if query.get("target") is not None and query["metric"] in (None, "revenue", "profit", "expenses"):
        query["growth_of"] = {"revenue": "revenue", "profit": "profit",
                              "expenses": "expenses"}.get(query["metric"], "revenue")
        query["metric"] = "achievement"
    if query["metric"] is None and query.get("cash") is not None:
        query["metric"] = "runway"
    if query["metric"] is None:
        return None, {"words": [], "asked": raw,
                      "why": "no operation was named; the catalogue has "
                             + ", ".join(sorted(METRICS))}
    return query, None


def month_number(word):
    for name in sorted(MONTHS, key=len, reverse=True):
        if word == name:
            return MONTHS[name]
    return None


def read_window(rest):
    """Pull the dates the words name, and hand back what is left of them."""
    for word in RELATIVE:
        if re.search(r"\b%s\b" % re.escape(word), rest):
            return {}, rest, ("`%s` is a window that moves, and a report has "
                              "to be reproducible: name the dates" % word)

    def month_end(month, year):
        return calendar.monthrange(year, month)[1]

    def take(pattern, builder):
        found = re.search(pattern, rest, re.I)
        if not found:
            return None
        return builder(found, rest[:found.start()] + " "
                       + rest[found.end():])

    def explicit(found, body):
        many = [int(g) for g in found.groups()]
        return ({"first": (many[1], many[2]), "last": (many[4], many[5]),
                 "year": many[0], "end_year": many[3]}, body)

    got = take(r"(\d{4})-(\d{1,2})-(\d{1,2})\s*(?:to|through|until|and)\s*"
               r"(\d{4})-(\d{1,2})-(\d{1,2})", explicit)

    if got is None:
        def day_range(found, body):
            first, day1, maybe_month, day2, year = found.groups()
            start_month = month_number(first)
            end_month = month_number(maybe_month) if maybe_month else \
                start_month
            last_day = int(day2) if day2 else month_end(end_month,
                                                        int(year) if year
                                                        else 2024)
            return ({"first": (start_month, int(day1)),
                     "last": (end_month, last_day),
                     "year": int(year) if year else None}, body)

        got = take(r"(?:from\s+)?(%s)\s+(\d{1,2})(?:st|nd|rd|th)?\s*"
                   r"(?:to|through|until|and)\s+(?:(%s)\s+)?(\d{1,2})(?:st|nd|rd"
                   r"|th)?(?:\s+(\d{4}))?" % (MONTH_RE, MONTH_RE), day_range)

    if got is None:
        def month_range(found, body):
            first, year1, second, year2 = found.groups()
            start_month = month_number(first)
            end_month = month_number(second)
            year = int(year1 or year2) if (year1 or year2) else None
            return ({"first": (start_month, 1),
                     "last": (end_month, 31), "year": year}, body)

        got = take(r"(?:from|between)?\s*(%s)(?:\s+(\d{4}))?\s+"
                   r"(?:to|through|until|and)\s+(%s)(?:\s+(\d{4}))?"
                   % (MONTH_RE, MONTH_RE), month_range)

    if got is None:
        def one_month(found, body):
            month = month_number(found.group(1))
            year = int(found.group(2)) if found.group(2) else None
            return ({"first": (month, 1), "last": (month, 31), "year": year},
                    body)

        got = take(r"(?:\b(?:in|for|during|of)\s+)?(%s)(?:\s+(\d{4}))?"
                   % MONTH_RE, one_month)

    if got is None:
        return {"first": None, "last": None, "year": None}, rest, None
    window, body = got
    window.setdefault("end_year", None)
    return window, body, None


def norm_header(h):
    """A header word for matching: lowercase, parenthetical/unit suffixes
    dropped, separators collapsed (`Revenue (USD)` reads as `revenue`,
    `ad_spend` as `ad spend`)."""
    s = re.sub(r"\(.*?\)", " ", str(h or "")).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def roles_of(header):
    """The column each role comes from, by the header's own words."""
    normed = [norm_header(h) for h in header]
    named = {}
    for role, aliases in ROLES.items():
        for alias in aliases:
            if norm_header(alias) in normed:
                named[role] = alias
                break
    return named


def load(path):
    """A table, with its columns read into the roles the catalogue needs."""
    with open(path, newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    if not raw:
        raise ValueError("%s has a header and no rows" % path)
    header = [h.strip().lower() for h in raw[0].keys()]
    named = roles_of(header)
    # Only the date is required here. Which money columns an answer needs
    # depends on the operation, and resolve() asks for exactly those: a table
    # with spend and no expenses answers a roas and must not be refused at the
    # door by a check that assumed every question is an roi.
    if "date" not in named:
        raise ValueError("the table has no date column; its header is %s"
                         % ", ".join(header))

    groups = [role for role in GROUPS if role in named]
    keymap = {}
    for _orig in raw[0].keys():
        keymap.setdefault(norm_header(_orig), _orig)

    def _cell(one, role):
        return (one.get(keymap.get(norm_header(named[role]), named[role]))
                or "").strip()

    rows = []
    for i, one in enumerate(raw):
        row = {}
        for role in ("gains", "expenses", "spend", "visitors", "conversions",
                     "leads", "units", "received", "inventory"):
            if role in named:
                cell = _cell(one, role).replace(",", "")
                try:
                    row[role] = Decimal(cell or "0")
                except Exception:
                    raise ValueError(
                        "row %d: %s value %r is not a number"
                        % (i + 2, role, cell))
        _draw = _cell(one, "date")[:10]
        try:
            row["date"] = datetime.date.fromisoformat(_draw)
        except Exception:
            raise ValueError(
                "row %d: date value %r is not an ISO date (YYYY-MM-DD)"
                % (i + 2, _draw))
        row["groups"] = {role: _cell(one, role) for role in groups}
        if "status" in named:
            row["status"] = _cell(one, "status")
        if "score" in named:
            _sc = _cell(one, "score").replace(",", "")
            try:
                row["score"] = Decimal(_sc or "0")
            except Exception:
                raise ValueError(
                    "row %d: score value %r is not a number" % (i + 2, _sc))
        rows.append(row)
    return {"rows": rows, "header": header, "named": named, "groups": groups,
            "has_spend": "spend" in named,
            "name": os.path.splitext(os.path.basename(path))[0], "path": path}


def resolve(query, table):
    """The query with its months turned into dates, and its columns checked."""
    if query["metric"] is None:
        return query, "no operation was named"
    metric = METRICS[query["metric"]]
    base = query["cost_base"]
    if base == "spend" and not table["has_spend"]:
        return query, ("you said spend, and this table has no spend column; "
                       "its header is " + ", ".join(table["header"]))
    if base is None:
        base = "expenses"
    if query["metric"] == "growth":
        _go = query.get("growth_of") or "revenue"
        needed = {"revenue": ["gains"],
                  "profit": ["gains", base],
                  "expenses": ["expenses"]}[_go]
    else:
        needed = [base if role == "cost_base" else role
                  for role in metric["needs"]]
    _m = query["metric"]
    if _m == "average":
        needed = {"revenue": ["gains"], "profit": ["gains", base],
                  "expenses": ["expenses"]}[query.get("avg_of") or "revenue"]
    elif _m == "cumulative":
        needed = {"revenue": ["gains"], "profit": ["gains", base],
                  "expenses": ["expenses"]}[query.get("cum_of") or "revenue"]
    elif _m == "achievement":
        needed = {"revenue": ["gains"], "profit": ["gains", base],
                  "expenses": ["expenses"]}[query.get("growth_of") or "revenue"]
        if not query.get("target"):
            return query, ("achievement needs a named target amount "
                           "(for example: vs target $100k)")
    elif _m in ("churn", "retention"):
        needed = []
    elif _m in ("revchurn", "grr", "nrr"):
        needed = ["gains"]
    elif _m == "ltv":
        needed = ["gains", "expenses"]
    elif _m in ("payback", "ltv_cac"):
        needed = ["gains", "expenses", "spend"]
    elif _m == "cac":
        needed = ["spend"]
    elif _m in ("active", "frequency"):
        needed = []
    elif _m == "runway" and not query.get("cash"):
        return query, ("runway needs the cash on hand named "
                       "(for example: runway on $50k cash)")
    absent = [role for role in needed if role not in table["named"]]
    if absent:
        return query, ("%s needs the %s column, and the table has %s"
                       % (query["metric"], ", ".join(absent),
                          ", ".join(table["header"])))
    if query["metric"] == "growth" and query.get("first") is None:
        return query, ("growth needs a window to compare against the equal "
                       "window before it; name the dates")
    if query.get("filter"):
        _f = query["filter"]

        def _vals(_r):
            return sorted({str(_row["groups"].get(_r, "")).strip()
                           for _row in table["rows"]
                           if str(_row["groups"].get(_r, "")).strip()})

        if _f["role"] is not None:
            if _f["role"] not in table["groups"]:
                return query, ("this table has no %s column to filter by; "
                               "it can split by %s"
                               % (_f["role"], ", ".join(table["groups"]) or "nothing"))
            _hits = [v for v in _vals(_f["role"]) if v.lower() == _f["value"]]
            if not _hits:
                return query, ("`%s` is not a %s in this table; %ss here: %s"
                               % (_f["value"], _f["role"], _f["role"],
                                  ", ".join(_vals(_f["role"])[:12])))
            out_filter = {"role": _f["role"], "value": _hits[0]}
        else:
            _hits = []
            for _r in table["groups"]:
                _m = [v for v in _vals(_r) if v.lower() == _f["value"]]
                if _m:
                    _hits.append((_r, _m[0]))
            if not _hits:
                _listing = "; ".join("%s: %s" % (_r, ", ".join(_vals(_r)[:8]))
                                     for _r in table["groups"]) or "nothing"
                return query, ("`%s` is not a value of any column this table "
                               "can split by (%s)" % (_f["value"], _listing))
            if len(_hits) > 1:
                return query, ("`%s` appears under %s; say which, like: "
                               "for %s %s"
                               % (_f["value"],
                                  " and ".join(r for r, _v in _hits),
                                  _hits[0][0], _f["value"]))
            out_filter = {"role": _hits[0][0], "value": _hits[0][1]}
    _identity = None
    if _m in ("cac", "active", "frequency", "churn", "retention", "revchurn",
              "grr", "nrr", "ltv", "payback", "ltv_cac"):
        _identity = ((out_filter or {}).get("role") if query.get("filter") else None) \
            or query.get("group") \
            or ("client" if "client" in table["groups"] else
                (table["groups"][0] if table["groups"] else None))
        if _identity is None:
            return query, ("this table has no client, campaign, region or "
                           "product column to count identities by")
        if _m in ("churn", "retention", "revchurn", "grr", "nrr", "ltv",
                  "payback", "ltv_cac"):
            if query.get("group"):
                return query, ("%s is measured over all %ss; drop per-%s"
                               % (_m, _identity, query["group"]))
            if query.get("first") is None:
                return query, ("%s needs a window plus the equal window "
                               "before it; name the dates" % _m)
        if _m == "cac" and query.get("group") and query["group"] != _identity:
            return query, ("cac is measured over all %ss by their first "
                           "appearance; drop per-%s or filter first"
                           % (_identity, query["group"]))
    if query["group"] is not None and query["group"] not in table["groups"]:
        return query, ("this table has no %s column; it can split by %s"
                       % (query["group"], ", ".join(table["groups"]) or
                          "nothing"))

    out = dict(query)
    out["cost_base"] = base
    if query.get("filter"):
        out["filter"] = out_filter
    if _identity:
        out["identity"] = _identity
    years = sorted({row["date"].year for row in table["rows"]})
    if out.get("first") is not None:
        year = out.get("year")
        if year is None:
            if len(years) != 1:
                return query, ("the table covers %s, so name the year"
                               % ", ".join(str(y) for y in years))
            year = years[0]
        first, last = out["first"], out["last"]
        start = datetime.date(year, first[0], first[1])
        end_year = out.get("end_year") or (year + 1 if (last[0], last[1]) <
                                           (first[0], first[1]) else year)
        end = datetime.date(end_year, last[0],
                            min(last[1], calendar.monthrange(end_year,
                                                             last[0])[1]))
        out["start"], out["end"] = start, end
    out["years"] = years
    if out.get("start") and out.get("end") and out["end"] < out["start"]:
        return query, "the end of the window comes before its start"
    return out, None
