#!/usr/bin/env python3
"""Uploaded JSON and Markdown tables are data, not just documents.

The XML/CSV upload path already parses records back out for business
questions. A JSON array of objects and a Markdown pipe table are the same
kind of table in a different syntax, so "Total sales?" must answer them with
the same arithmetic - while a JSON config or Markdown prose stays a
document, and a broken JSON file is refused with the parser's own reason.

Every expected figure is computed here from the rows with plain Python, so
the parser and the arithmetic are checked against independent code.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_uploaded_json_test")
STAGE = os.path.join(ROOT, "stage")
os.environ["TMPDIR"] = os.path.join(ROOT, "tmp")
os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(
    p for p in (os.environ.get("REBAR_MCP_ALLOWED_ROOTS", ""), ROOT) if p)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)
os.makedirs(os.environ["TMPDIR"])

ROWS = [
    {"order_id": "SO-1001", "customer": "Acme Corp", "quantity": 2,
     "unit_price": 19.99, "currency": "USD"},
    {"order_id": "SO-1002", "customer": "Beta LLC", "quantity": 1,
     "unit_price": 249.50, "currency": "USD"},
    {"order_id": "SO-1003", "customer": "Acme Corp", "quantity": 5,
     "unit_price": 19.99, "currency": "USD"},
    {"order_id": "SO-1004", "customer": "Euro GmbH", "quantity": 4,
     "unit_price": 18.00, "currency": "EUR"},
]
WANT = {}
for row in ROWS:
    WANT[row["currency"]] = round(
        WANT.get(row["currency"], 0.0)
        + row["quantity"] * row["unit_price"], 2)


def stage(name, body):
    path = os.path.join(STAGE, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body if isinstance(body, str) else json.dumps(body))
    return path


def fresh(sub):
    return tool_ctl.ToolCtl(user="alice",
                           data=os.path.join(ROOT, "data", sub))


def upload(ctl, name, body):
    return ctl.handle("Read that", files=[(name, stage(name, body))])


def rendered(r):
    return rebar_api.render(r or {})


def total_answered(r):
    text = str((r or {}).get("value") or "")
    return (r or {}).get("status") == "done" and all(
        ("%.2f" % want) in text for want in WANT.values())


# --- 1. a JSON array of objects is a table ------------------------------
ctl = fresh("array")
r = upload(ctl, "orders.json", json.dumps(ROWS))
gate("JSON array upload summarizes records",
     r.get("status") == "done" and "4 records" in str(r.get("value")),
     str(r.get("value"))[:120])
r = ctl.handle("Total sales?")
gate("JSON array answers Total sales", total_answered(r),
     str(r.get("value"))[:160])

# --- 2. an API envelope is the same table -------------------------------
ctl = fresh("envelope")
r = upload(ctl, "orders.json", json.dumps({"orders": ROWS}))
gate("JSON envelope upload summarizes records",
     r.get("status") == "done" and "4 records" in str(r.get("value")),
     str(r.get("value"))[:120])
r = ctl.handle("Total sales?")
gate("JSON envelope answers Total sales", total_answered(r),
     str(r.get("value"))[:160])

# --- 3. a Markdown pipe table is a table --------------------------------
head = "| order_id | customer | quantity | unit_price | currency |"
sep = "|---|---|---|---|---|"
body = "\n".join("| %s | %s | %s | %s | %s |"
                % (x["order_id"], x["customer"], x["quantity"],
                   x["unit_price"], x["currency"]) for x in ROWS)
ctl = fresh("markdown")
r = upload(ctl, "orders.md", "\n".join([head, sep, body]) + "\n")
gate("Markdown table upload summarizes records",
     r.get("status") == "done" and "4 records" in str(r.get("value")),
     str(r.get("value"))[:120])
r = ctl.handle("Total sales?")
gate("Markdown table answers Total sales", total_answered(r),
     str(r.get("value"))[:160])

# --- 4. documents that share the extension stay documents --------------
ctl = fresh("prose")
r = upload(ctl, "notes.md", "# Notes\n\nJust prose, no table here.\n")
gate("prose Markdown stays a document",
     r.get("status") == "done" and "lines" in str(r.get("value"))
     and "records" not in str(r.get("value")), str(r.get("value"))[:120])
ctl = fresh("config")
r = upload(ctl, "config.json",
           json.dumps({"retries": 3, "nested": {"a": [1, 2]}}))
gate("a JSON config stays a document",
     r.get("status") == "done" and "records" not in str(r.get("value")),
     str(r.get("value"))[:120])

# --- 5. broken JSON is refused by the parser, not answered --------------
ctl = fresh("broken")
upload(ctl, "broken.json", '{"orders": [')
r = ctl.handle("Total sales?")
gate("broken JSON refuses with the parser's reason",
     r.get("status") == "abstain"
     and "could not be read" in str(r.get("detail")),
     str(r.get("detail"))[:160])

# --- 6. every answer is chat text, never raw result JSON ----------------
for sub, ask in (("array", "Total sales?"), ("markdown", "Total sales?")):
    ctl = fresh(sub)
    upload(ctl, "orders.json" if sub == "array" else "orders.md",
           json.dumps(ROWS) if sub == "array"
           else "\n".join([head, sep, body]) + "\n")
    text = rendered(ctl.handle(ask))
    gate("%s answer renders as text" % sub,
         bool(text.strip()) and not text.lstrip().startswith('{"status"'),
         text[:120])

print("%d fail(s)" % FAIL)
print("UPLOADED-JSON-DONE: %d" % FAIL)
sys.exit(1 if FAIL else 0)
