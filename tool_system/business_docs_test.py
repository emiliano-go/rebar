#!/usr/bin/env python3
"""Business documents workload: the questions a real business asks of files.

A representative mixed workload (CSV, XML, JSON, Markdown and a plain-text
invoice) is uploaded through the same path a user's files take, and every
answer is checked twice: the tool response through the MCP split (ToolCtl is
the MCP client of the rebar-mcp tool server) and the rendered chat text
through rebar_api.render (the HTTP render path).

Gates:
  1.  quarterly revenue by region and by product (grouped totals)
  2.  top customers, ranked inside each currency
  3.  margin after discounts and tax, and the refusal when cost is absent
  4.  invoice totals and overdue days from a due-date column
  5.  multi-file join (orders + a customer lookup) and precedence: a newer
      file that cannot answer never hides an older one that can
  6.  currency conversion and mixed-currency totals (never added together
      unless a target currency was asked for, then summed in that currency)
  7.  unit/quantity averages, and a line-amount column not multiplied twice
  8.  time-period comparisons: Q3 vs Q4 and the year-over-year table
  9.  exports in the requested formats (CSV, JSON, XLSX, Markdown), including
      "export that" after a computed table
  10. ambiguous/insufficient data: named refusals, never a guessed figure
  11. a large table (2000 rows)
  12. malformed files: broken XML/JSON, an empty header-only CSV, a ragged CSV
      whose dropped values are said out loud
  13. a multi-turn conversation: total -> "and in EUR?" -> "now by region"
      -> "where did you get that?" -> "export that as CSV"
  14. the same file name uploaded twice: the newest copy wins

Runs hermetically: the totem memory off, a throwaway data root under TMPDIR,
and auto-web off so no answer can leave the machine. It needs the rebar-mcp
tool server: point the MCP home at that checkout (see rebartools/mcp_client)
or have the sibling checkout/installed package.

Run: .venv/bin/python tool_system/business_docs_test.py
Exit 0 = every gate passes.
"""
import csv
import datetime
import json
import os
import shutil
import sys
import tempfile
import zipfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_business_docs_test")
STAGE = os.path.join(ROOT, "stage")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(ROOT, "organ"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAILS = 0
GATES = 0


def gate(name, ok, detail=""):
    global FAILS, GATES
    GATES += 1
    if not ok:
        FAILS += 1
    print("%-58s %s %s" % (name, "PASS" if ok else "FAIL",
                          str(detail)[:220]), flush=True)


def fresh(sub):
    """A ToolCtl with its own data root and no way to reach the web."""
    ctl = tool_ctl.ToolCtl(user="alice", data=os.path.join(ROOT, sub))
    ctl._auto_web = False
    return ctl


def stage(name, body):
    path = os.path.join(STAGE, name)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(body)
    return path


def upload(ctl, name, body, ask="Read that"):
    return ctl.handle(ask, files=[(name, stage(name, body))])


def ask(ctl, text):
    """One turn: the tool response and its rendered chat text."""
    r = ctl.handle(text) or {}
    t = rebar_api.render(r)
    # the render path must always produce text, never raw result JSON
    gate("render %r is chat text" % text[:36],
         isinstance(t, str) and t.strip() and not t.lstrip().startswith("{"),
         t[:120])
    if "|" in t:
        gate("render %r keeps the table" % text[:28],
             t.count("|") >= 6, t[:120])
    return r, t


def value(r):
    return (r or {}).get("value") or ""


# ---------------------------------------------------------------- fixtures
BUSINESS = """order_id,customer,region,product,quantity,unit_price,discount,tax,currency,order_date,due_date
SO-1001,Acme Corp,North,Widget A,10,100,0.10,0.05,USD,2026-07-05,2026-08-04
SO-1002,Beta LLC,South,Widget B,5,200,0.00,0.05,USD,2026-08-14,2026-09-13
SO-1003,Acme Corp,North,Widget A,2,100,0.20,0.05,USD,2026-10-02,2026-11-01
SO-1004,Gamma SA,East,Widget C,4,50,0.00,0.10,USD,2026-11-20,2026-12-20
SO-1005,Delta GmbH,West,Widget B,1,200,0.05,0.19,EUR,2026-12-01,2026-12-15
SO-1006,Beta LLC,South,Widget C,20,50,0.15,0.05,USD,2026-12-10,2026-12-25
"""
INVOICES = """invoice_id,customer,amount,due_date
IN-1,Acme,1000.00,%s
IN-2,Beta,500.00,%s
IN-3,Gamma,250.00,%s
"""
ctl = fresh("business")
upload(ctl, "orders.csv", BUSINESS)

# --- 1. quarterly revenue by region and product --------------------------
r, t = ask(ctl, "What is total revenue by region?")
gate("revenue by region: North 1200, South 2000",
     r.get("tool") == "docs" and "| USD | North | 1,200.00 | 2 |" in t
     and "| USD | South | 2,000.00 | 2 |" in t, t[:200])
r, t = ask(ctl, "Revenue by product?")
gate("revenue by product keeps currencies apart",
     "| USD | Widget A | 1,200.00 | 2 |" in t and "| EUR | Widget B |" in t,
     t[:200])

# --- 2. top customers ----------------------------------------------------
r, t = ask(ctl, "Who are the top customers?")
gate("top customers ranked by order value",
     "| USD | Beta LLC | 2,000.00 | 2 |" in t
     and t.index("Beta LLC") < t.index("Acme Corp"), t[:240])
gate("top customers never mixes EUR into the USD rank",
     "| EUR | Delta GmbH | 200.00 | 1 |" in t, t[:240])

# --- 3. margin after discounts and tax ------------------------------------
r, t = ask(ctl, "What is the margin after discounts and tax?")
gate("margin without a cost column is refused by name",
     r.get("tool") == "docs" and "no margin field" in t
     and "I won't guess" in t, t[:200])
r, t = ask(ctl, "What is the total after discount?")
gate("net total applies the discount and the tax",
     "| USD | 3,275.50 | 5 |" in t and "| EUR | 226.10 | 1 |" in t, t[:220])
r, t = ask(ctl, "What is the total tax collected?")
gate("tax collected is the tax figure, not the gross total",
     "| USD | 165.50 | 5 |" in t and "| EUR | 36.10 | 1 |" in t, t[:220])
r, t = ask(ctl, "Total revenue?")
gate("a plain total says discount and tax are not applied",
     "Discount and tax are not applied" in t and "3,400.00" in t, t[:220])

# --- 4. invoice totals and overdue days -----------------------------------
today = datetime.date.today()
past = today - datetime.timedelta(days=10)
future = today + datetime.timedelta(days=10)
inv = INVOICES % (past.isoformat(), future.isoformat(), past.isoformat())
ctl_inv = fresh("invoices")
upload(ctl_inv, "invoices.csv", inv)
r, t = ask(ctl_inv, "Total amount?")
gate("invoice total sums the amount column",
     "| (none) | 1,750.00 | 3 |" in t, t[:200])
r, t = ask(ctl_inv, "How many days overdue is each invoice?")
gate("overdue days counted from the due date",
     "| IN-1 | %s | 10 |" % past.isoformat() in t
     and "not yet due" in t, t[:260])
r, t = ask(ctl_inv, "Which invoices are overdue?")
gate("an overdue filter drops the not-yet-due invoice",
     "IN-1" in t and "IN-3" in t and "IN-2" not in t, t[:260])

# --- 5. multi-file join and precedence ------------------------------------
JOIN_ORDERS = """order_id,customer,quantity,unit_price,currency
J-1,Acme,2,100,USD
J-2,Beta,1,200,USD
J-3,Acme,3,50,USD
"""
CUSTOMERS = """customer,region,segment
Acme,North,Enterprise
Beta,South,SMB
"""
ctl_join = fresh("join")
upload(ctl_join, "join-orders.csv", JOIN_ORDERS)
upload(ctl_join, "customers.csv", CUSTOMERS)
r, t = ask(ctl_join, "What is total revenue by region?")
gate("a join supplies the region column",
     "| USD | North | 350.00 | 2 |" in t
     and "| USD | South | 200.00 | 1 |" in t, t[:240])
r, t = ask(ctl_join, "Total sales?")
gate("a newer unreachable file does not hide an older answer",
     "550.00" in t and "Source: join-orders.csv" in t, t[:240])

# --- 6. currency conversion and mixed-currency totals --------------------
r, t = ask(ctl, "What are the total sales in EUR?")
gate("converted totals are summed in the target currency",
     "In EUR" in t and "Total in EUR:" in t, t[:240])
gate("a converted total drops the 'never added' warning",
     "never added together" not in t, t[:240])
r, t = ask(ctl, "Total revenue?")
gate("mixed currencies are never added without a target",
     "| USD | 3,400.00 | 5 |" in t and "| EUR | 200.00 | 1 |" in t
     and "Currencies are grouped and never added together" in t, t[:240])
ctl_nocur = fresh("nocur")
upload(ctl_nocur, "nocur.csv",
      "order_id,quantity,unit_price\nA,2,100\nB,1,50\n")
r, t = ask(ctl_nocur, "Total sales?")
gate("a file without a currency column shows (none), not a blank cell",
     "| (none) | 250.00 | 2 |" in t, t[:200])

# --- 7. unit/quantity averages and line amounts --------------------------
r, t = ask(ctl, "What is the average quantity per order?")
gate("average quantity is the mean of the quantity column",
     "| USD | 8.20 | 5 |" in t, t[:200])
r, t = ask(ctl, "What is the average order value?")
gate("average order value is quantity x unit_price",
     "| USD | 680.00 | 5 |" in t, t[:200])
ctl_amb = fresh("ambiguous")
upload(ctl_amb, "ambiguous.csv",
      "order_id,amount,unit_price,quantity\nA,500,50,2\nB,300,30,1\n")
r, t = ask(ctl_amb, "Total sales?")
gate("a line amount is not multiplied by quantity again",
     "| (none) | 130.00 | 2 |" in t, t[:200])

# --- 8. time-period comparisons -----------------------------------------
r, t = ask(ctl, "Compare Q3 vs Q4 revenue.")
gate("Q3 vs Q4 shows both quarters per currency",
     "| USD | 2026-Q3 | 2,000.00 | 2 |" in t
     and "| USD | 2026-Q4 | 1,400.00 | 3 |" in t
     and "| EUR | 2026-Q4 | 200.00 | 1 |" in t, t[:260])
r, t = ask(ctl, "How does this year compare to last year?")
gate("year-over-year is a table of the years in the data",
     "| USD | 2026 | 3,400.00 | 5 |" in t and "year comparison" in t,
     t[:260])

# --- 9. exports in the requested formats ---------------------------------
r, t = ask(ctl, "Top customers?")
r, t = ask(ctl, "export that as CSV")
gate("export that: the computed table, not every raw row",
     r.get("downloads") and "4 records" in t
     and "Top customer" in t, t[:200])
if r.get("downloads"):
    path = r["downloads"][0]["path"]
    with open(path, newline="", encoding="utf-8") as fh:
        got = list(csv.reader(fh))
gate("the exported CSV holds the table's header and rows",
         got[0][:2] == ["Currency", "Customer"] and len(got) == 5, got[:5])
r, t = ask(ctl, "export all as JSON")
gate("export all as JSON is a re-openable file",
     r.get("downloads") and json.load(
         open(r["downloads"][0]["path"], encoding="utf-8"))["rows"],
     t[:160])
r, t = ask(ctl, "export all as XLSX")
gate("export all as XLSX is a real zip package",
     r.get("downloads") and zipfile.is_zipfile(r["downloads"][0]["path"]),
     t[:160])
r, t = ask(ctl, "export all as Markdown")
gate("export all as Markdown writes a table",
     r.get("downloads") and "|" in open(
         r["downloads"][0]["path"], encoding="utf-8").read(), t[:160])

# --- 10. ambiguous / insufficient data refusals --------------------------
r, t = ask(ctl, "What is total revenue by country?")
gate("a group-by column the file lacks is refused by name",
     "no country column to group by" in t, t[:200])
ctl_empty = fresh("empty")
upload(ctl_empty, "empty.csv", "order_id,customer,quantity,unit_price\n")
r, t = ask(ctl_empty, "Total sales?")
gate("an empty file refuses instead of inventing a zero",
     r.get("status") == "abstain" and "no records" in t, t[:200])

# --- 11. a large table ---------------------------------------------------
lines = ["order_id,customer,quantity,unit_price,currency"]
expect = 0.0
for i in range(2000):
    q, p = 1 + i % 9, 10 + (i % 90)
    expect += q * p
    lines.append("L-%04d,Cust%03d,%d,%d,USD" % (i, i % 50, q, p))
ctl_big = fresh("big")
upload(ctl_big, "large.csv", "\n".join(lines) + "\n")
r, t = ask(ctl_big, "Total revenue?")
gate("a 2000-row table totals exactly",
     "{:,.2f}".format(expect) in t and "| 2000 |" in t,
     t[:200])

# --- 12. malformed files -------------------------------------------------
ctl_bad = fresh("bad")
upload(ctl_bad, "broken.xml", "<orders><order><id>1</id></orders>")
r, t = ask(ctl_bad, "Total sales?")
gate("malformed XML is refused with the parser's reason",
     r.get("status") == "abstain" and "could not be read" in t
     and "mismatched tag" in t, t[:220])
ctl_bad = fresh("badjson")
upload(ctl_bad, "broken.json", '{"orders": [')
r, t = ask(ctl_bad, "Total sales?")
gate("malformed JSON is refused with the parser's reason",
     r.get("status") == "abstain" and "could not be read" in t, t[:220])
ctl_rag = fresh("ragged")
upload(ctl_rag, "ragged.csv",
      "order_id,customer,quantity,unit_price\n"
      "SO-1,Acme,2,100\nSO-2,Beta,1\nSO-3,Gamma,3,50,EXTRA\n")
r, t = ask(ctl_rag, "Total sales?")
gate("ragged CSV rows are counted and said, not silently dropped",
     "more values than the header" in t
     and "fewer values than the header" in t, t[:260])

# --- 13. multi-turn conversation ----------------------------------------
r, t = ask(ctl, "Total sales?")
r, t = ask(ctl, "and in EUR?")
gate("'and in EUR?' reuses the previous metric",
     "In EUR" in t and "Total in EUR:" in t, t[:220])
r, t = ask(ctl, "now by region")
gate("'now by region' keeps the metric and the conversion",
     "| Region |" in t and "In EUR" in t, t[:220])
r, t = ask(ctl, "where did you get that?")
gate("'where did you get that?' cites the last data answer",
     "Source:" in t and "orders.csv" in t, t[:200])
r, t = ask(ctl, "export that as CSV")
gate("multi-turn export writes the last table",
     r.get("downloads") and "records" in t, t[:200])

# --- 14. same name, newer copy wins --------------------------------------
ctl_prec = fresh("precedence")
upload(ctl_prec, "orders.csv", "order_id,quantity,unit_price\nA,1,10\n")
upload(ctl_prec, "orders.csv", "order_id,quantity,unit_price\nA,1,99\n")
r, t = ask(ctl_prec, "Total sales?")
gate("the newest copy of a file is the one answered from",
     "99.00" in t and "10.00" not in t, t[:200])

# ---------------------------------------------------------------- done
shutil.rmtree(ROOT, ignore_errors=True)
print("\n%d gate(s), %d fail(s)" % (GATES, FAILS))
print("BUSINESS-DOCS-DONE: %d" % FAILS)
sys.exit(1 if FAILS else 0)
