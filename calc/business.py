"""Answering a money question over a table, with the operation in the open.

A question about a table has two halves: which operation the words name, and
what the values are. The values come from the file. The operation comes from a
catalogue of six, each with its formula and its denominator written down, so an
answer can be argued with instead of trusted.

``prover/phrase.py`` beside this package reads words into Lean statements. This
reads words into a row operation, because the part that generalises from "is n
times one still n" to "what is the roi per client" is the rename, not the
checker. What changes is the checker: a percentage is settled by exact decimal
arithmetic, and a theorem is settled by a compile.

The same three honesty rules hold it:

    an unknown word is a refusal that names it, never a silent drop, because a
    dropped word is a different question;

    a ratio is the ratio of the sums, not the mean of the ratios, and the reply
    says which denominator it used;

    a window is inclusive at both ends and is echoed, so a date range can be
    corrected rather than argued about.

Nothing here talks to a model. The catalogue is text in and numbers out, which
is what makes it testable.
"""

import argparse
import calendar
import csv
import datetime
import os
import re
import sys
from decimal import Decimal, getcontext, ROUND_HALF_UP

getcontext().prec = 28

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: Column headers people use, by the role the catalogue needs them in. The
#: first name is the one an answer prints.
ROLES = {
    "gains": ("gains", "gain", "revenue", "revenues", "sales", "income",
              "turnover", "receipts"),
    "expenses": ("expenses", "expense", "cost", "costs", "cogs",
                 "cost of goods", "outgoings"),
    "spend": ("spend", "ad spend", "adspend", "ad_spend", "marketing",
              "marketing spend", "media spend"),
    "date": ("date", "day", "period", "week"),
    "client": ("client", "clients", "customer", "customers", "account",
               "accounts"),
    "campaign": ("campaign", "campaigns", "channel", "source"),
    "region": ("region", "regions", "market", "country", "territory"),
    "product": ("product", "products", "sku", "item", "line"),
}

#: The group columns a question may ask to split by.
GROUPS = ("client", "campaign", "region", "product")

#: Metrics, each with what it needs, what it computes, and how to say it. The
#: formula string is printed in the answer: a number whose definition is hidden
#: is a number nobody can disagree with.
METRICS = {
    "roi": {
        "needs": ("gains", "cost_base"),
        "formula": "(gains - {cost_base}) / {cost_base}",
        "says": "profit over cost, so what every unit spent returns",
        "ratio": True,
    },
    "margin": {
        "needs": ("gains", "cost_base"),
        "formula": "(gains - {cost_base}) / gains",
        "says": "profit over revenue, so what every unit of sales keeps",
        "ratio": True,
    },
    "profit": {
        "needs": ("gains", "cost_base"),
        "formula": "gains - {cost_base}",
        "says": "revenue less cost",
        "ratio": False,
    },
    "revenue": {
        "needs": ("gains",),
        "formula": "gains",
        "says": "the gains column summed",
        "ratio": False,
    },
    "expenses": {
        "needs": ("expenses",),
        "formula": "expenses",
        "says": "the expenses column summed",
        "ratio": False,
    },
    "roas": {
        "needs": ("gains", "spend"),
        "formula": "gains / spend",
        "says": "revenue per unit of ad spend",
        "ratio": True,
    },
}

#: How a value reads. A return is a percentage of what was spent; a roas is a
#: multiple of it, and printing 5.14x as 513.89% would be a different claim.
UNITS = {"roi": "%", "margin": "%", "roas": "x"}

#: Metric phrases, longest first: "return on ad spend" must not be read as
#: "return", and "profit margin" must not be read as "profit".
METRIC_WORDS = [
    (r"\breturn\s+on\s+ad\s+spend\b", "roas"),
    (r"\broas\b", "roas"),
    (r"\breturn\s+on\s+investment\b", "roi"),
    (r"\broi\b", "roi"),
    (r"\bprofit\s+margin\b", "margin"),
    (r"\bmargin\b", "margin"),
    (r"\bprofit\b", "profit"),
    (r"\brevenues?\b", "revenue"),
    (r"\bsales\b", "revenue"),
    (r"\bgains?\b", "revenue"),
    (r"\bincome\b", "revenue"),
    (r"\bturnover\b", "revenue"),
    (r"\bexpenses?\b", "expenses"),
    (r"\bcosts?\b", "expenses"),
]

#: A cost base named in the words decides the denominator before the metric
#: reads it, because "roi on ad spend" is a different division.
COST_BASE_WORDS = [
    (r"\b(?:ad|marketing|media)\s+spend\b", "spend"),
    (r"\bon\s+(?:the\s+)?spend\b", "spend"),
]

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

MONTH_RE = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|"
            r"nov(?:ember)?|dec(?:ember)?)")

#: Question framing and words that carry no operation. Anything outside this
#: set that the catalogue did not consume is refused by name.
FILLER = {
    "a", "an", "the", "what", "whats", "is", "are", "was", "were", "be",
    "of", "in", "for", "on", "at", "from", "to", "and", "or", "per", "by",
    "each", "all", "overall", "total", "sum", "calculate", "compute", "tell",
    "me", "us", "give", "show", "how", "much", "many", "please", "our", "my",
    "their", "its", "this", "that", "these", "those", "data", "table", "row",
    "rows", "between", "through", "until", "time", "period", "month", "year",
    "date", "dates", "split", "grouped", "group", "it", "do", "does", "with",
    "across", "company", "business", "s", "as", "were", "we", "you",
}

#: A window that moves needs a clock, so it is refused rather than guessed.
RELATIVE = ("last", "next", "this", "yesterday", "today", "tomorrow",
            "ytd", "quarter", "weekly", "recent", "previous", "current")

#: A table named in the words. The word for a table has to be there, or "the
#: roi of the sales" would name a file called sales.
SOURCE_RE = (r"\b(?:in|from|on|using|of|within)\s+(?:the\s+|our\s+|my\s+)?"
             r"([a-z0-9_\-]+?)\s+(?:table|file|csv|report|sheet)\b")
CSV_RE = r"\b([a-z0-9_\-]+\.csv)\b"

#: Month and day, before the year is known: a date cannot exist without one,
#: and which year the words mean depends on the table.
NO_WINDOW = {"first": None, "last": None, "year": None}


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
             "start": None, "end": None}

    query["source"], rest = read_source(rest)

    for pattern, name in COST_BASE_WORDS:
        found = re.search(pattern, rest)
        if found:
            query["cost_base"] = name
            rest = rest[:found.start()] + " " + rest[found.end():]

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

    unknown = [w for w in tokens(rest) if w not in FILLER and w]
    if unknown:
        return None, {"words": unknown, "asked": raw,
                      "why": "those words name no column and no operation"}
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


def roles_of(header):
    """The column each role comes from, by the header's own words."""
    named = {}
    for role, aliases in ROLES.items():
        for alias in aliases:
            if alias in header:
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
    rows = []
    for one in raw:
        row = {}
        for role in ("gains", "expenses", "spend"):
            if role in named:
                cell = (one.get(named[role]) or "").strip().replace(",", "")
                row[role] = Decimal(cell or "0")
        row["date"] = datetime.date.fromisoformat(
            (one.get(named["date"]) or "").strip()[:10])
        row["groups"] = {role: (one.get(named[role]) or "").strip()
                         for role in groups}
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
    needed = [base if role == "cost_base" else role
              for role in metric["needs"]]
    absent = [role for role in needed if role not in table["named"]]
    if absent:
        return query, ("%s needs the %s column, and the table has %s"
                       % (query["metric"], ", ".join(absent),
                          ", ".join(table["header"])))
    if query["group"] is not None and query["group"] not in table["groups"]:
        return query, ("this table has no %s column; it can split by %s"
                       % (query["group"], ", ".join(table["groups"]) or
                          "nothing"))

    out = dict(query)
    out["cost_base"] = base
    years = sorted({row["date"].year for row in table["rows"]})
    if out.get("first") is not None:
        year = out.get("year")
        if year is None:
            if len(years) != 1:
                return query, ("the table covers %s, so name the year"
                               % ", ".join(str(y) for y in years))
            year = years[0]
        first, last = out["first"], out["last"]
        last_day = min(last[1], calendar.monthrange(year, last[0])[1])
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


def answer(table, query):
    """The rows the window holds, one value per group, and the definition."""
    start, end = query.get("start"), query.get("end")
    held = [row for row in table["rows"]
            if (start is None or row["date"] >= start)
            and (end is None or row["date"] <= end)]
    base = query["cost_base"]
    metric = METRICS[query["metric"]]

    def parts(bucket):
        gains = sum((row.get("gains", Decimal(0)) for row in bucket),
                    Decimal(0))
        spend = sum((row.get("spend", Decimal(0)) for row in bucket),
                    Decimal(0))
        cost = spend if base == "spend" else sum(
            (row.get("expenses", Decimal(0)) for row in bucket), Decimal(0))
        return gains, cost, spend

    def split_of(gains, cost, spend):
        """The numerator and denominator the named operation asks for."""
        name = query["metric"]
        if name == "roi":
            return gains - cost, cost
        if name == "margin":
            return gains - cost, gains
        if name == "profit":
            return gains - cost, None
        if name == "revenue":
            return gains, None
        if name == "expenses":
            return cost, None
        if name == "roas":
            return gains, spend
        raise KeyError(name)

    def line_for(rows, key):
        gains, cost, spend = parts(rows)
        numerator, denominator = split_of(gains, cost, spend)
        if denominator is None:
            value, undefined = numerator, False
        elif denominator == 0:
            value, undefined = None, True
        else:
            value = (numerator / denominator).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
            undefined = False
        return {"group": key, "gains": gains, "cost": cost, "spend": spend,
                "numerator": numerator, "denominator": denominator,
                "value": value, "undefined": undefined, "rows": len(rows)}

    buckets = {}
    if query["group"] is None:
        buckets["all"] = held
    else:
        for row in held:
            buckets.setdefault(row["groups"].get(query["group"], ""),
                               []).append(row)
    lines = [line_for(buckets[key], key or "(blank)")
             for key in sorted(buckets)]

    total = None
    if len(lines) > 1:
        total = line_for(held, "all")
        total.pop("group")
    return {"ok": True, "asked": query.get("asked"),
            "metric": query["metric"], "group": query["group"], "cost_base": base,
            "label": window_label(start, end), "lines": lines, "total": total,
            "held": len(held), "formula": metric["formula"].format(
                cost_base=base), "says": metric["says"],
            "ratio": metric["ratio"], "unit": UNITS.get(query["metric"], ""),
            "source": table.get("name"), "source_rows": len(table["rows"]),
            "first": min((row["date"] for row in table["rows"]), default=None),
            "last": max((row["date"] for row in table["rows"]), default=None)}


def window_label(start, end):
    if start is None and end is None:
        return "the whole table"
    if start is None:
        return "everything up to %s" % end.isoformat()
    if end is None:
        return "everything from %s" % start.isoformat()
    if start == end:
        return start.isoformat()
    return "%s to %s" % (start.isoformat(), end.isoformat())


def money(value):
    return "{:,.2f}".format(value)


def shown(payload, line):
    if line.get("undefined"):
        return "undefined"
    unit = payload.get("unit")
    if unit == "%":
        return "{:.2f}%".format(line["value"] * 100)
    if unit == "x":
        return "{:.2f}x".format(line["value"])
    return money(line["value"])


def quote(text_value):
    return '"%s"' % (text_value or "")


def text(payload):
    """The answer, with the reading and the definition in front of the number."""
    if not payload.get("ok"):
        asked = (payload.get("asked") or "").strip()
        note = payload.get("why") or "the question could not be read"
        words = payload.get("words") or []
        named = ""
        if words:
            named = ": " + ", ".join("`%s`" % w for w in words)
        listing = ""
        candidates = payload.get("candidates") or []
        if candidates:
            listing = "\n\n" + "\n".join(
                "- `%s`, %s row(s), %s to %s"
                % (c["name"], "{:,}".format(c["rows"]), c["first"], c["last"])
                for c in candidates)
        return ("I cannot turn %s into an operation on the table%s.\n\n%s%s"
                % (quote(asked), named, note, listing))

    lines = ["You asked: %s" % payload["asked"], ""]
    if payload.get("source"):
        lines.append("From `%s`, %s row(s), %s to %s."
                     % (payload["source"],
                        "{:,}".format(payload.get("source_rows") or 0),
                        payload["first"].isoformat(),
                        payload["last"].isoformat()))
        lines.append("")
    lines.append("I read that as %s over %s, %s."
                 % (payload["metric"], payload["group"] or "the whole table",
                    payload["label"]))
    lines.append("")
    lines.append("%s = %s, %s." % (payload["metric"], payload["formula"],
                                   payload["says"]))
    if payload["ratio"]:
        lines.append("A ratio of the sums, not the mean of the ratios.")
    lines.append("")
    if not payload["held"]:
        lines.append("That window holds no rows, so there is nothing to "
                     "report. The table runs %s to %s."
                     % (payload["first"].isoformat(),
                        payload["last"].isoformat()))
        return "\n".join(lines)
    if payload["ratio"]:
        body = ["| group | numerator | denominator | %s |"
                % payload["metric"], "| --- | --- | --- | --- |"]
        for line in payload["lines"]:
            body.append("| %s | %s | %s | %s |"
                        % (line["group"], money(line["numerator"]),
                           money(line["denominator"] or 0),
                           shown(payload, line)))
        if payload["total"] is not None:
            body.append("| all | %s | %s | %s |"
                        % (money(payload["total"]["numerator"]),
                           money(payload["total"]["denominator"] or 0),
                           shown(payload, payload["total"])))
    else:
        body = ["| group | %s |" % payload["metric"], "| --- | --- |"]
        for line in payload["lines"]:
            body.append("| %s | %s |" % (line["group"], shown(payload, line)))
        if payload["total"] is not None:
            body.append("| all | %s |" % shown(payload, payload["total"]))
    lines.extend(body)
    lines.append("")
    lines.append("%d row(s) in the window." % payload["held"])
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="a money question over one csv or a directory of them")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--table")
    where.add_argument("--dir")
    ap.add_argument("--ask")
    ap.add_argument("--list", action="store_true",
                    help="show the tables in --dir and what each can answer")
    a = ap.parse_args(argv)
    if a.dir:
        import sources
        entries = sources.scan(a.dir)
        if a.list:
            print(sources.text(entries))
            return 0 if entries else 1
        if not a.ask:
            ap.error("--dir needs --ask or --list")
        query, refusal = read(a.ask)
        if query is None:
            print(text(refusal or {}))
            return 1
        entry, refusal = sources.choose(entries, query)
        if entry is None:
            print(text(refusal or {}))
            return 1
        table = load(entry["path"])
        query["asked"] = a.ask
        fixed, why = resolve(query, table)
        if why:
            print(text({"asked": a.ask, "why": why}))
            return 1
        print(text(answer(table, fixed)))
        return 0
    if not a.ask:
        ap.error("--table needs --ask")
    table = load(a.table)
    query, refusal = read(a.ask)
    if query is None:
        print(text(refusal or {}))
        return 1
    query["asked"] = a.ask
    fixed, why = resolve(query, table)
    if why:
        print(text({"asked": a.ask, "why": why}))
        return 1
    print(text(answer(table, fixed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
