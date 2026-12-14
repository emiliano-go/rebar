"""A money question, read as an operation and settled by exact arithmetic.

The catalogue maps words onto six operations. This suite holds it to the same
three rules the prover's phrase reader is held to, and to the one the prover
does not need:

  1. a word the catalogue cannot place is refused by name, never dropped;
  2. a ratio is the ratio of the sums, not the mean of the ratios, and the
     reply says which denominator it used;
  3. a window is inclusive at both ends and is echoed back;
  4. money is exact decimal, so a total is the same number twice.

The fourth is why this package exists apart from Lean: the shape that
generalises from "is n times one still n" to "what is the roi per client" is
the rename from words to an operation, and what has to change with the domain
is only the checker.

No toolchain and no model: this file runs on a bare machine.

Run: python3 calc/business_test.py
"""

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import business as ask  # noqa: E402

FAILS = []
TOTAL = [0]


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


def built(header, rows):
    """A csv written the way a reader would receive one, then loaded."""
    handle, path = tempfile.mkstemp(suffix=".csv")
    os.close(handle)
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(header + "\n")
            for row in rows:
                handle.write(row + "\n")
        return ask.load(path)
    finally:
        os.remove(path)


def asked(table, question):
    """The answer, or the refusal, for one question against one table."""
    query, refusal = ask.read(question)
    if query is None:
        return None, refusal
    query["asked"] = question
    fixed, why = ask.resolve(query, table)
    if why:
        return None, {"why": why, "asked": question}
    return ask.answer(table, fixed), None


def example():
    return ask.load(os.path.join(HERE, "example.csv"))


def main():
    table = example()

    got, why = asked(table, "what is the roi per client for november")
    gate("the reading names the operation, the split and the window",
         got is not None and got["metric"] == "roi"
         and got["group"] == "client"
         and got["label"] == "2026-11-01 to 2026-11-30",
         got and (got["metric"], got["group"], got["label"]))

    groups = {line["group"]: line["value"] for line in got["lines"]}
    mean = sum(groups.values()) / len(groups)
    gate("a ratio is the ratio of the sums, not the mean of the ratios",
         got["total"]["value"] == Decimal("0.6087") and mean != Decimal("0.6087"),
         "total %s against mean %s" % (got["total"]["value"], mean))

    gate("every group is answered, including the ones that lost money",
         sorted(groups) == ["acme", "bolt", "cove"]
         and groups["cove"] == Decimal("-0.7500"), groups)

    edges = built("date,client,gains,expenses",
                  ["2026-10-01,acme,100.00,50.00",
                   "2026-10-31,acme,100.00,50.00",
                   "2026-09-30,acme,999.00,999.00"])
    edge, _ = asked(edges, "revenue from october 1 to october 31")
    gate("a window is inclusive at both ends", edge["held"] == 2,
         "%d rows" % edge["held"])

    got, why = asked(table, "forecast the roi per client in november")
    gate("an unknown word is refused by name",
         got is None and why.get("words") == ["forecast"], why)

    got, why = asked(table, "roi and profit per client in november")
    gate("two operations named is a refusal, not a choice",
         got is None and "two operations" in why.get("why", ""), why)

    got, why = asked(table, "roi per region in november")
    gate("a split the table cannot make is refused",
         got is None and "no region column" in why.get("why", ""), why)

    plain = built("date,client,gains,expenses", ["2026-11-02,acme,10.00,4.00"])
    got, why = asked(plain, "roas per client in november")
    gate("a metric whose column is absent is refused by column",
         got is None and "spend" in why.get("why", ""), why)

    got, why = asked(plain, "roi on ad spend in november")
    gate("a cost base named but absent is refused",
         got is None and "no spend column" in why.get("why", ""), why)

    got, why = asked(table, "roi per client last month")
    gate("a window that moves is refused, with the reason",
         got is None and "last" in why.get("why", ""), why)

    two_years = built("date,client,gains,expenses",
                      ["2025-11-04,acme,10.00,4.00",
                       "2026-11-04,acme,10.00,4.00"])
    got, why = asked(two_years, "roi per client in november")
    gate("a month in two years is refused rather than guessed",
         got is None and "2025, 2026" in why.get("why", ""), why)

    broke = built("date,client,gains,expenses",
                  ["2026-11-02,acme,10.00,0.00"])
    got, why = asked(broke, "roi per client in november")
    gate("a zero denominator is undefined, not infinite",
         got is not None and got["lines"][0]["undefined"] is True
         and "undefined" in ask.text(got), got and got["lines"][0])

    cents = built("date,client,gains,expenses",
                  ["2026-11-02,acme,0.10,0.00",
                   "2026-11-03,acme,0.20,0.00"])
    got, why = asked(cents, "revenue in november")
    gate("money stays exact decimal",
         got["lines"][0]["value"] == Decimal("0.30"),
         got["lines"][0]["value"])

    alias = built("date,client,revenue,cost",
                  ["2026-11-02,acme,10.00,4.00"])
    got, why = asked(alias, "roi per client in november")
    gate("a header in other words is read into the same roles",
         got is not None and got["lines"][0]["value"] == Decimal("1.5000"),
         got and got["lines"][0]["value"])

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = ask.main(["--table", os.path.join(HERE, "example.csv"),
                         "--ask", "what is the roi per client for november"])
    printed = buffer.getvalue()
    gate("the cli answers end to end",
         code == 0 and "60.87%" in printed and "| acme |" in printed,
         printed.splitlines()[-3:] if printed else "")

    got, _ = asked(table, "revenue")
    gate("no window means the whole table", got["label"] == "the whole table"
         and got["held"] == 12, (got["label"], got["held"]))

    got, _ = asked(table, "roi per client in december")
    gate("a window with no rows says so instead of failing",
         got is not None and got["held"] == 0
         and "no rows" in ask.text(got), ask.text(got).splitlines()[-1])

    got, _ = asked(table, "roas per client in november")
    gate("a roas is a multiple and reads as one",
         "5.14x" in ask.text(got), ask.text(got).splitlines()[-1])

    got, _ = asked(table, "roi on ad spend per client in november")
    gate("a named cost base changes the denominator and says so",
         got["cost_base"] == "spend" and "(gains - spend) / spend" in
         got["formula"], got and got["formula"])

    got, why = asked(table, "per client in november")
    gate("a question with no operation names the catalogue",
         got is None and "roi" in why.get("why", ""), why)

    broken = []
    for name, spec in sorted(ask.METRICS.items()):
        filled = spec["formula"].format(cost_base="expenses")
        if not spec["needs"] or not spec["says"] or not filled:
            broken.append(name)
            continue
        for role in spec["needs"]:
            column = "expenses" if role == "cost_base" else role
            if column not in filled:
                broken.append("%s misses %s" % (name, column))
    gate("every operation states its formula and its columns",
         broken == [], broken)

    query, _ = ask.read("what is the roi per client in november in the "
                        "marketing table")
    gate("a table named in the words is read as a source",
         query is not None and query["source"] == "marketing",
         query["source"] if query else "refused")

    query, _ = ask.read("what is the roi of the sales for november")
    gate("a noun after of is data, not a table to open",
         query is not None and query["source"] is None
         and query["metric"] == "roi",
         "source %s, metric %s" % (query["source"], query["metric"])
         if query else "refused")

    # --- parse refusals, header normalization, filter, currency, share, growth
    try:
        built("date,client,gains,expenses", ["2026-11-02,acme,abc,4.00"])
        _bad = "no error"
    except ValueError as _exc:
        _bad = str(_exc)
    gate("a non-numeric money cell is a named refusal, not a traceback",
         "row 2" in _bad and "gains" in _bad, _bad)

    try:
        built("date,client,gains,expenses", ["not-a-date,acme,10.00,4.00"])
        _bad = "no error"
    except ValueError as _exc:
        _bad = str(_exc)
    gate("a malformed date cell is a named refusal, not a traceback",
         "row 2" in _bad and "date" in _bad, _bad)

    hdr = built("Date (UTC),Client,Revenue (USD),Cost",
                ["2026-11-02,acme,10.00,4.00"])
    got, why = asked(hdr, "roi in november")
    gate("headers match by normalized role words (units and case do not matter)",
         got is not None and got["lines"][0]["value"] == Decimal("1.5000"),
         (got["lines"][0]["value"] if got else why))

    got, why = asked(table, "roi for acme in november")
    gate("a bare group value filters to its rows",
         got is not None and got["filter"]["role"] == "client"
         and got["filter"]["value"] == "acme"
         and got["lines"][0]["value"] == Decimal("2.0000"), got and got.get("filter"))

    got, why = asked(table, "roi for client acme in november")
    gate("an explicit-role filter reads the same way",
         got is not None and got["filter"] == {"role": "client", "value": "acme"},
         got and got.get("filter"))

    got, why = asked(table, "roi for zzz in november")
    gate("an unknown filter value is refused by name with the choices",
         got is None and "zzz" in why.get("why", "") and "acme" in why.get("why", ""),
         why)

    got, why = asked(table, "roi per client in november in usd")
    gate("a currency word in the question prefixes money, not ratios",
         got is not None and "USD2,000.00" in ask.text(got)
         and "200.00%" in ask.text(got), got and ask.text(got)[:200])

    small = built("date,client,gains,expenses",
                  ["2026-11-02,acme,300.00,10.00",
                   "2026-11-03,bolt,100.00,10.00"])
    got, why = asked(small, "share of revenue per client in november")
    vals = {ln["group"]: ln["value"] for ln in got["lines"]} if got else {}
    gate("share is each group's slice of the window total",
         vals.get("acme") == Decimal("0.7500") and vals.get("bolt") == Decimal("0.2500"),
         vals)

    grow = built("date,client,gains,expenses",
                 ["2026-10-15,acme,100.00,10.00",
                  "2026-11-15,acme,150.00,10.00"])
    got, why = asked(grow, "revenue growth in november")
    gate("growth compares against the equal-length window before",
         got is not None and got["lines"][0]["value"] == Decimal("0.5000"),
         got and got["lines"][0]["value"])

    got, why = asked(grow, "revenue growth")
    gate("growth without a window is refused by name",
         got is None and "window" in why.get("why", ""), why)

    total = TOTAL[0]
    print("ASK-DONE %d/%d" % (total - len(FAILS), total))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
