"""Table vocabulary: column roles, the metric catalogue, and the words the reader knows."""
from decimal import Decimal, getcontext, ROUND_HALF_UP
import os
import sys


import argparse
import calendar
import csv
import datetime
import os
import re
import sys
from decimal import Decimal, getcontext, ROUND_HALF_UP

getcontext().prec = 28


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
