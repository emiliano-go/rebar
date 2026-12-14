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
    "visitors": ("visitors", "visits", "sessions", "traffic"),
    "conversions": ("conversions", "conversion", "converts", "signups"),
    "leads": ("leads", "lead", "qualified leads"),
    "inventory": ("inventory", "stock", "stock value", "inventory cost",
                  "avg inventory", "average inventory"),
    "units": ("units", "unit", "qty", "quantity"),
    "received": ("received", "units received", "received units", "inbound units"),
    "status": ("status", "outcome", "stage", "result"),
    "score": ("score", "rating", "nps score"),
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
    "share": {
        "needs": ("gains",),
        "formula": "gains / total gains in window",
        "says": "this group's slice of the whole",
        "ratio": True,
    },
    # growth's needs depend on growth_of (revenue|profit|expenses) and are
    # resolved in resolve(); the static entry only carries the reading.
    "growth": {
        "needs": ("gains",),
        "formula": "gains now vs gains in previous equal-length window",
        "says": "change against the equal window before it",
        "ratio": True,
    },
    "markup": {
        "needs": ("gains", "cost_base"),
        "formula": "(gains - {cost_base}) / {cost_base}",
        "says": "markup on cost, so what each unit of cost adds",
        "ratio": True,
    },
    "expratio": {
        "needs": ("expenses", "gains"),
        "formula": "expenses / gains",
        "says": "cost per unit of revenue",
        "ratio": True,
    },
    "beroas": {
        "needs": ("gains", "expenses"),
        "formula": "gains / (gains - expenses)",
        "says": "roas at which profit is zero, at this margin",
        "ratio": True,
    },
    "average": {
        "needs": ("gains",),
        "formula": "gains / rows",
        "says": "average gains per row in the window",
        "ratio": False,
    },
    "conversion": {
        "needs": ("visitors", "conversions"),
        "formula": "conversions / visitors",
        "says": "share of visitors who converted",
        "ratio": True,
    },
    "cpl": {
        "needs": ("spend", "leads"),
        "formula": "spend / leads",
        "says": "what one lead costs",
        "ratio": False,
    },
    "cac": {
        "needs": ("spend",),
        "formula": "spend / new identities in window",
        "says": "what one new identity costs to acquire (first seen in this table)",
        "ratio": False,
    },
    "active": {
        "needs": (),
        "formula": "distinct identities in window",
        "says": "identities with at least one row in the window",
        "ratio": False,
    },
    "frequency": {
        "needs": (),
        "formula": "rows / distinct identities in window",
        "says": "rows per active identity in the window",
        "ratio": False,
    },
    "median": {
        "needs": ("gains",),
        "formula": "median of gains over rows in window",
        "says": "the middle row's gains",
        "ratio": False,
    },
    "percentile": {
        "needs": ("gains",),
        "formula": "percentile (nearest-rank) of gains over rows",
        "says": "the row value below which the given share of rows fall",
        "ratio": False,
    },
    "cumulative": {
        "needs": ("gains",),
        "formula": "gains running total over the window by date",
        "says": "the running sum, day by day",
        "ratio": False,
    },
    "churn": {
        "needs": (),
        "formula": "lost identities / identities at window start",
        "says": "share of identities active before the window that did not return",
        "ratio": True,
    },
    "retention": {
        "needs": (),
        "formula": "retained identities / identities at window start",
        "says": "share of identities active before the window that returned",
        "ratio": True,
    },
    "revchurn": {
        "needs": ("gains",),
        "formula": "lost identities' previous gains / previous window gains",
        "says": "share of previous revenue from identities that did not return",
        "ratio": True,
    },
    "grr": {
        "needs": ("gains",),
        "formula": "gains kept: (start - churned - contraction) / start gains",
        "says": "revenue kept from the starting base, before expansion",
        "ratio": True,
    },
    "nrr": {
        "needs": ("gains",),
        "formula": "gains kept plus expansion: (start - churned - contraction + expansion) / start gains",
        "says": "whether the existing base grows or shrinks on its own",
        "ratio": True,
    },
    "ltv": {
        "needs": ("gains", "expenses"),
        "formula": "ARPA * ((gains - expenses) / gains) / churn (measured, equal windows)",
        "says": "gross profit per identity over a lifetime at the measured churn rate",
        "ratio": False,
    },
    "payback": {
        "needs": ("gains", "expenses", "spend"),
        "formula": "CAC (spend / new) / (ARPA * ((gains - expenses) / gains)), months",
        "says": "months of gross profit to earn back acquisition cost",
        "ratio": False,
    },
    "ltv_cac": {
        "needs": ("gains", "expenses", "spend"),
        "formula": "LTV (ARPA * ((gains - expenses) / gains) / churn) / CAC (spend / new)",
        "says": "lifetime gross profit per unit of acquisition cost",
        "ratio": False,
    },
    "gmroi": {
        "needs": ("gains", "expenses", "inventory"),
        "formula": "(gains - expenses) / average inventory",
        "says": "gross margin returned per unit of average inventory cost",
        "ratio": False,
    },
    "turnover": {
        "needs": ("expenses", "inventory"),
        "formula": "expenses / average inventory",
        "says": "how many times average inventory cost turned over",
        "ratio": False,
    },
    "dio": {
        "needs": ("expenses", "inventory"),
        "formula": "365 * average inventory / expenses (days)",
        "says": "days of inventory on hand at the window's cost rate",
        "ratio": False,
    },
    "sellthrough": {
        "needs": ("units", "received"),
        "formula": "units sold / units received",
        "says": "share of received units that sold in the window",
        "ratio": True,
    },
    "upt": {
        "needs": ("units",),
        "formula": "units / rows",
        "says": "units per transaction-row in the window",
        "ratio": False,
    },
    "netprice": {
        "needs": ("gains", "units"),
        "formula": "gains / units",
        "says": "average net price per unit",
        "ratio": False,
    },
    "winrate": {
        "needs": ("status",),
        "formula": "won (by status) / (won + lost)",
        "says": "share of decided rows that were won",
        "ratio": True,
    },
    "nps": {
        "needs": ("score",),
        "formula": "(promoters - detractors) / scored rows",
        "says": "net promoter score on a 0-10 scale (promoters 9-10, detractors 0-6)",
        "ratio": True,
    },
    "achievement": {
        "needs": ("gains",),
        "formula": "gains actual / target",
        "says": "share of the named target the window reached",
        "ratio": True,
    },
    "burn": {
        "needs": ("gains", "expenses"),
        "formula": "monthly net outflow: (expenses - gains) scaled to 30.4375 days",
        "says": "cash burned per month at the window's rate",
        "ratio": False,
    },
    "runway": {
        "needs": ("gains", "expenses"),
        "formula": "cash / monthly (expenses - gains) burn (months)",
        "says": "months until cash runs out at the window's burn rate",
        "ratio": False,
    },
}

#: How a value reads. A return is a percentage of what was spent; a roas is a
#: multiple of it, and printing 5.14x as 513.89% would be a different claim.
UNITS = {"roi": "%", "margin": "%", "markup": "%", "expratio": "%",
         "roas": "x", "share": "%", "growth": "%", "beroas": "x",
         "conversion": "%", "churn": "%", "retention": "%",
         "revchurn": "%", "grr": "%", "nrr": "%", "winrate": "%",
         "nps": "%", "sellthrough": "%", "achievement": "%"}

#: Metric phrases, longest first: "return on ad spend" must not be read as
#: "return", and "profit margin" must not be read as "profit".
METRIC_WORDS = [
    (r"\bbreak[- ]even\s+roas\b", "beroas"),
    (r"\bcost\s+per\s+lead\b|\bcpl\b", "cpl"),
    (r"\bcac\s+payback\b|\bpayback\b", "payback"),
    (r"\bltv\s*[:/]\s*cac\b|\bltv\s+to\s+cac\b", "ltv_cac"),
    (r"\bcustomer\s+acquisition\s+cost\b|\bcac\b", "cac"),
    (r"\blifetime\s+value\b|\bltv\b", "ltv"),
    (r"\bgross\s+revenue\s+retention\b|\bgrr\b", "grr"),
    (r"\bnet\s+revenue\s+retention\b|\bnrr\b", "nrr"),
    (r"\brevenue\s+churn\b", "revchurn"),
    (r"\bchurn\b", "churn"),
    (r"\bretention\b", "retention"),
    (r"\bgmroi\b", "gmroi"),
    (r"\binventory\s+turnover\b", "turnover"),
    (r"\bdays\s+inventory|\bdio\b", "dio"),
    (r"\bsell[- ]through\b", "sellthrough"),
    (r"\bunits\s+per\s+transaction\b|\bupt\b", "upt"),
    (r"\baverage\s+net\s+price\b|\bnet\s+price\b", "netprice"),
    (r"\bwin\s*rate\b", "winrate"),
    (r"\bnps\b|\bnet\s+promoter\b", "nps"),
    (r"\bconversion\s+rate\b|\bconversions?\b", "conversion"),
    (r"\bactive\s+(customers|clients|accounts)\b", "active"),
    (r"\bpurchase\s+frequency\b", "frequency"),
    (r"\bmedian\b", "median"),
    (r"\bpercentile\b", "percentile"),
    (r"\bcumulative\b", "cumulative"),
    (r"\bexpense\s+ratio\b|\bcost\s+ratio\b", "expratio"),
    (r"\bmarkup\b", "markup"),
    (r"\bburn(?:\s+rate)?\b", "burn"),
    (r"\bshare\b", "share"),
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
     "vs", "versus",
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
    base = query["cost_base"]
    metric_name = query["metric"]
    metric = METRICS[metric_name]
    _flt = query.get("filter")

    def _filtered(rows):
        if not _flt:
            return rows
        return [r for r in rows
                if str(r["groups"].get(_flt["role"], "")).strip().lower()
                == _flt["value"].lower()]

    held = _filtered([row for row in table["rows"]
                      if (start is None or row["date"] >= start)
                      and (end is None or row["date"] <= end)])
    _COHORT = ("churn", "retention", "revchurn", "grr", "nrr", "ltv",
               "payback", "ltv_cac")
    prev_held = []
    if (metric_name == "growth" or metric_name in _COHORT) \
            and start is not None and end is not None:
        _span = (end - start).days + 1
        _pend = start - datetime.timedelta(days=1)
        _pstart = _pend - datetime.timedelta(days=_span - 1)
        prev_held = _filtered(
            [row for row in table["rows"] if _pstart <= row["date"] <= _pend])

    def _sums(bucket):
        out = {}
        for role in ("gains", "expenses", "spend", "visitors", "conversions",
                     "leads", "units", "received", "inventory"):
            out[role] = sum((row.get(role, Decimal(0)) for row in bucket),
                            Decimal(0))
        _inv = [row["inventory"] for row in bucket if "inventory" in row]
        out["avg_inventory"] = (sum(_inv, Decimal(0)) / len(_inv)
                               if _inv else Decimal(0))
        out["rows"] = len(bucket)
        return out

    def _baseval(S, which):
        if which == "profit":
            return S["gains"] - (S["spend"] if base == "spend" else S["expenses"])
        if which == "expenses":
            return S["spend"] if base == "spend" else S["expenses"]
        return S["gains"]

    _total_gains = sum((row.get("gains", Decimal(0)) for row in held),
                       Decimal(0))
    _idrole = query.get("identity")

    def _distinct(bucket):
        return {str(r["groups"].get(_idrole, "")).strip() for r in bucket
                if str(r["groups"].get(_idrole, "")).strip()}

    _first_seen = {}
    if metric_name in ("cac", "ltv_cac", "payback") and _idrole:
        for _r in table["rows"]:
            _v = str(_r["groups"].get(_idrole, "")).strip()
            if _v and (_v not in _first_seen or _r["date"] < _first_seen[_v]):
                _first_seen[_v] = _r["date"]

    def _new_count(key=None):
        n = 0
        for _v, _d in _first_seen.items():
            if start is not None and not (start <= _d <= end):
                continue
            if key is not None and _v != key:
                continue
            n += 1
        return n

    def _cohort():
        def _rev(rows):
            d = {}
            for r in rows:
                k = str(r["groups"].get(_idrole, "")).strip()
                if k:
                    d[k] = d.get(k, Decimal(0)) + r.get("gains", Decimal(0))
            return d
        cur_rev, prev_rev = _rev(held), _rev(prev_held)
        cur_ids, prev_ids = set(cur_rev), set(prev_rev)
        retained = prev_ids & cur_ids
        lost = prev_ids - cur_ids
        churned_rev = sum((prev_rev.get(k, Decimal(0)) for k in lost), Decimal(0))
        contraction = sum((max(prev_rev.get(k, Decimal(0))
                                - cur_rev.get(k, Decimal(0)), Decimal(0))
                           for k in retained), Decimal(0))
        expansion = sum((max(cur_rev.get(k, Decimal(0))
                              - prev_rev.get(k, Decimal(0)), Decimal(0))
                         for k in retained), Decimal(0))
        return {
            "start_ids": prev_ids, "retained": retained, "lost": lost,
            "start_rev": sum(prev_rev.values(), Decimal(0)),
            "churned_rev": churned_rev, "contraction": contraction,
            "expansion": expansion, "cur_total": sum(cur_rev.values(), Decimal(0)),
            "active_cur": len(cur_ids),
        }

    def line_for(rows, key, prev_rows=None):
        S = _sums(rows)
        g = S["gains"]
        cst = S["spend"] if base == "spend" else S["expenses"]
        sp = S["spend"]
        num = den = val = None
        undef = False

        def _ratio(n, d):
            if d is None:
                return n, None, n, False
            if d == 0:
                return n, d, None, True
            return n, d, (n / d).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP), False

        if metric_name == "growth":
            _go = query.get("growth_of") or "revenue"
            cur = _baseval(S, _go)
            prv = _baseval(_sums(prev_rows or []), _go)
            num, den = cur, prv
            val, undef = ((None, True) if den == 0 else
                          (((num - den) / den).quantize(
                              Decimal("0.0001"), rounding=ROUND_HALF_UP), False))
        elif metric_name == "share":
            num, den, val, undef = _ratio(g, _total_gains)
        elif metric_name == "markup":
            num, den, val, undef = _ratio(g - cst, cst)
        elif metric_name == "expratio":
            num, den, val, undef = _ratio(S["expenses"], g)
        elif metric_name == "beroas":
            num, den = g, g - S["expenses"]
            val, undef = (None, True) if den <= 0 else (
                (num / den).quantize(Decimal("0.0001"),
                                     rounding=ROUND_HALF_UP), False)
        elif metric_name == "average":
            num, den, val, undef = _ratio(
                _baseval(S, query.get("avg_of") or "revenue"),
                Decimal(len(rows)))
        elif metric_name == "conversion":
            num, den, val, undef = _ratio(S["conversions"], S["visitors"])
        elif metric_name == "cpl":
            num, den, val, undef = _ratio(sp, S["leads"])
        elif metric_name == "cac":
            num, den, val, undef = _ratio(
                sp, Decimal(_new_count(key if query.get("group") else None)))
        elif metric_name == "active":
            num, den, val, undef = Decimal(len(_distinct(rows))), None, \
                Decimal(len(_distinct(rows))), False
        elif metric_name == "frequency":
            num, den, val, undef = _ratio(
                Decimal(len(rows)), Decimal(len(_distinct(rows))))
        elif metric_name in ("median", "percentile"):
            vals = sorted(row.get("gains", Decimal(0)) for row in rows)
            if not vals:
                num, den, val, undef = Decimal(0), None, None, True
            elif metric_name == "median":
                _m = len(vals) // 2
                val = vals[_m] if len(vals) % 2 else (vals[_m - 1] + vals[_m]) / 2
                num, den, undef = val, None, False
            else:
                _pct = int(query.get("pct") or 90)
                _idx = max(0, -(-_pct * len(vals) // 100) - 1)
                val = vals[min(_idx, len(vals) - 1)]
                num, den, undef = val, None, False
        elif metric_name == "cumulative":
            num, den, val, undef = _baseval(S, query.get("cum_of") or "revenue"), None, None, False
            val = num
        elif metric_name == "gmroi":
            num, den, val, undef = _ratio(g - S["expenses"], S["avg_inventory"])
        elif metric_name == "turnover":
            num, den, val, undef = _ratio(S["expenses"], S["avg_inventory"])
        elif metric_name == "dio":
            num, den, val, undef = _ratio(Decimal(365) * S["avg_inventory"],
                                          S["expenses"])
        elif metric_name == "sellthrough":
            num, den, val, undef = _ratio(S["units"], S["received"])
        elif metric_name == "upt":
            num, den, val, undef = _ratio(S["units"], Decimal(len(rows)))
        elif metric_name == "netprice":
            num, den, val, undef = _ratio(g, S["units"])
        elif metric_name == "winrate":
            _won = _lost = 0
            for _r in rows:
                _v = str(_r.get("status", "")).lower().strip()
                if re.search(r"\b(won|win|converted)\b|closed[- ]won", _v):
                    _won += 1
                elif re.search(r"\b(lost|lose)\b|closed[- ]lost", _v):
                    _lost += 1
            num, den, val, undef = _ratio(Decimal(_won), Decimal(_won + _lost))
        elif metric_name == "nps":
            _sc = [row["score"] for row in rows if "score" in row]
            _prom = sum(1 for s in _sc if s >= 9)
            _det = sum(1 for s in _sc if s <= 6)
            num, den, val, undef = _ratio(Decimal(_prom - _det),
                                          Decimal(len(_sc)))
        elif metric_name == "achievement":
            num, den, val, undef = _ratio(
                _baseval(S, query.get("growth_of") or "revenue"),
                query.get("target") or Decimal(0))
        elif metric_name in ("burn", "runway"):
            _net = S["expenses"] - g
            if start is not None and end is not None:
                _days = (end - start).days + 1
            elif table["rows"]:
                _days = (max(r["date"] for r in table["rows"])
                         - min(r["date"] for r in table["rows"])).days + 1
            else:
                _days = 1
            _monthly = _net * Decimal("30.4375") / Decimal(_days)
            if metric_name == "burn":
                num, den, val, undef = _monthly, None, _monthly, False
            elif _monthly <= 0:
                num, den, val, undef = query.get("cash") or Decimal(0), _monthly, None, True
            else:
                num, den, val, undef = _ratio(query.get("cash") or Decimal(0),
                                              _monthly)
        else:
            # standard catalogue split
            if metric_name == "roi":
                num, den = g - cst, cst
            elif metric_name == "margin":
                num, den = g - cst, g
            elif metric_name == "profit":
                num, den = g - cst, None
            elif metric_name == "revenue":
                num, den = g, None
            elif metric_name == "expenses":
                num, den = cst, None
            elif metric_name == "roas":
                num, den = g, sp
            else:
                raise KeyError(metric_name)
            if den is None:
                val, undef = num, False
            elif den == 0:
                val, undef = None, True
            else:
                val = (num / den).quantize(Decimal("0.0001"),
                                            rounding=ROUND_HALF_UP)
                undef = False
        return {"group": key, "gains": g, "cost": cst, "spend": sp,
                "numerator": num, "denominator": den,
                "value": val, "undefined": undef, "rows": len(rows)}

    total = None
    if metric_name in _COHORT or metric_name in ("ltv", "payback", "ltv_cac"):
        co = _cohort()
        _curS = _sums(held)
        _margin = None
        if _curS["gains"]:
            _margin = (_curS["gains"] - _curS["expenses"]) / _curS["gains"]
        _arpa = (_curS["gains"] / co["active_cur"]) if co["active_cur"] else None
        _churn = (Decimal(len(co["lost"])) / Decimal(len(co["start_ids"]))
                  if co["start_ids"] else None)
        _cac = None
        if _first_seen:
            _nc = _new_count()
            if _nc:
                _cac = _curS["spend"] / Decimal(_nc)
        if metric_name == "churn":
            num, den = Decimal(len(co["lost"])), Decimal(len(co["start_ids"]))
            val = None if not co["start_ids"] else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "retention":
            num, den = Decimal(len(co["retained"])), Decimal(len(co["start_ids"]))
            val = None if not co["start_ids"] else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "revchurn":
            num, den = co["churned_rev"], co["start_rev"]
            val = None if not den else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "grr":
            num = co["start_rev"] - co["churned_rev"] - co["contraction"]
            den = co["start_rev"]
            val = None if not den else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "nrr":
            num = (co["start_rev"] - co["churned_rev"] - co["contraction"]
                   + co["expansion"])
            den = co["start_rev"]
            val = None if not den else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "ltv":
            if _churn and _arpa is not None and _margin is not None:
                num, den = _arpa * _margin, _churn
                val = (num / den).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP)
            else:
                num, den, val = Decimal(0), _churn or Decimal(0), None
        elif metric_name == "payback":
            if _cac is not None and _arpa is not None and _margin:
                num, den = _cac, _arpa * _margin
                val = (num / den).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP)
            else:
                num, den, val = Decimal(0), Decimal(0), None
        else:  # ltv_cac
            if _churn and _arpa is not None and _margin is not None and _cac:
                num = _arpa * _margin / _churn
                den = _cac
                val = (num / den).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP)
            else:
                num, den, val = Decimal(0), Decimal(0), None
        lines = [{"group": "all", "gains": _curS["gains"],
                  "cost": _curS["expenses"], "spend": _curS["spend"],
                  "numerator": num, "denominator": den, "value": val,
                  "undefined": val is None, "rows": len(held)}]
    else:
        buckets = {}
        prev_buckets = {}
        if query["group"] is None:
            buckets["all"] = held
            prev_buckets["all"] = prev_held
        else:
            for row in held:
                buckets.setdefault(row["groups"].get(query["group"], ""),
                                   []).append(row)
            for row in prev_held:
                prev_buckets.setdefault(row["groups"].get(query["group"], ""),
                                        []).append(row)
        lines = [line_for(buckets[key], key or "(blank)",
                          prev_buckets.get(key, []))
                 for key in sorted(buckets)]
        if len(lines) > 1:
            total = line_for(held, "all", prev_held)
            total.pop("group")

    series = None
    if metric_name == "cumulative" and query["group"] is None:
        _per_day = {}
        for row in held:
            _one = _sums([row])
            _v = _baseval(_one, query.get("cum_of") or "revenue")
            _per_day[row["date"]] = _per_day.get(row["date"], Decimal(0)) + _v
        series = []
        _run = Decimal(0)
        for _d in sorted(_per_day):
            _run += _per_day[_d]
            series.append((_d.isoformat(), _run))
    _formula = metric["formula"].format(cost_base=base)
    if metric_name == "growth":
        _formula = "%s now vs previous equal-length window" % (
            query.get("growth_of") or "revenue")
    elif metric_name == "cac":
        _formula = "spend / new %ss in window (first seen in this table)" % (
            _idrole or "identity")
    elif metric_name == "active":
        _formula = "distinct %ss in window" % (_idrole or "identity")
    elif metric_name == "frequency":
        _formula = "rows / distinct %ss in window" % (_idrole or "identity")
    elif metric_name == "percentile":
        _formula = "p%s of gains over rows (nearest-rank)" % (
            query.get("pct") or 90)
    return {"ok": True, "asked": query.get("asked"),
            "filter": _flt, "currency": query.get("currency", ""),
            "growth_of": query.get("growth_of"),
            "avg_of": query.get("avg_of"), "cum_of": query.get("cum_of"),
            "identity": _idrole, "pct": query.get("pct"),
            "target": query.get("target"), "cash": query.get("cash"),
            "series": series,
            "metric": metric_name, "group": query["group"],
            "cost_base": base,
            "label": window_label(start, end), "lines": lines,
            "total": total, "held": len(held), "formula": _formula,
            "says": metric["says"],
            "ratio": metric["ratio"], "unit": UNITS.get(metric_name, ""),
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


def money(value, cur=""):
    return "{}{:,.2f}".format(("-" if value < 0 else "") + cur, abs(value))


def shown(payload, line):
    if line.get("undefined"):
        return "undefined"
    unit = payload.get("unit")
    if unit == "%":
        return "{:.2f}%".format(line["value"] * 100)
    if unit == "x":
        return "{:.2f}x".format(line["value"])
    return money(line["value"], payload.get("currency", ""))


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
    _reading = ("I read that as %s over %s for %s, %s."
                % (payload["metric"], payload["group"] or "the whole table",
                   payload["filter"]["value"], payload["label"])
                if payload.get("filter") else
                "I read that as %s over %s, %s."
                % (payload["metric"], payload["group"] or "the whole table",
                   payload["label"]))
    lines.append(_reading)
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
                        % (line["group"], money(line["numerator"], payload.get("currency", "")),
                           money(line["denominator"] or 0, payload.get("currency", "")),
                           shown(payload, line)))
        if payload["total"] is not None:
            body.append("| all | %s | %s | %s |"
                        % (money(payload["total"]["numerator"], payload.get("currency", "")),
                           money(payload["total"]["denominator"] or 0, payload.get("currency", "")),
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
        try:
            table = load(entry["path"])
        except ValueError as exc:
            print(text({"asked": a.ask, "why": str(exc)}))
            return 1
        query["asked"] = a.ask
        fixed, why = resolve(query, table)
        if why:
            print(text({"asked": a.ask, "why": why}))
            return 1
        print(text(answer(table, fixed)))
        return 0
    if not a.ask:
        ap.error("--table needs --ask")
    try:
        table = load(a.table)
    except ValueError as exc:
        print(text({"asked": a.ask, "why": str(exc)}))
        return 1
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
