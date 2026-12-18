#!/usr/bin/env python3
"""Data export from natural language: content, format and source choice.

The export command has three independent decisions, and this suite pins each:

  1. content - "export all" writes the full rows; "export average of sales
                and average per country" writes a computed summary. A
                previous aggregate is never replayed as "all".
  2. format  - named format words pick the writer: xlsx, csv, pdf, docx,
                md, json; pages/printable map to a paginated PDF and say so.
  3. source  - newest uploaded XML/CSV, else the connected database table,
                else the last list/query.

Every generated file is re-opened with a real reader (zipfile + XML for
xlsx/docx, a content-stream text scan for pdf, csv/json for the rest), so a
writer that emits a plausible suffix but a broken file fails here.
"""
import csv
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_export_test")
STAGE = os.path.join(ROOT, "stage")
os.environ["TMPDIR"] = os.path.join(ROOT, "tmp")

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-52s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)
os.makedirs(os.environ["TMPDIR"])

ROWS = [
    ("SO-1001", "Acme Corp", "Widget A", 2, 19.99, "USD", "2026-11-01"),
    ("SO-1002", "Beta LLC", "Gadget B", 1, 249.50, "USD", "2026-11-02"),
    ("SO-1003", "Acme Corp", "Widget A", 5, 19.99, "USD", "2026-12-03"),
    ("SO-1004", "Gamma Inc", "Widget C", 3, 12.25, "USD", "2026-12-04"),
    ("SO-1005", "Delta Ltd", "Gadget B", 2, 249.50, "USD", "2026-11-05"),
    ("SO-1006", "Beta LLC", "Support plan", 1, 99.00, "USD", "2026-12-06"),
    ("SO-1007", "Euro GmbH", "Widget A", 4, 18.00, "EUR", "2026-11-07"),
    ("SO-1008", "Euro GmbH", "Gadget B", 1, 220.00, "EUR", "2026-12-08"),
]
FIELDS = ("order_id", "customer", "product", "quantity", "unit_price",
          "currency", "ordered_at")


def orders_xml(rows):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<orders>"]
    for oid, cust, prod, qty, price, cur, when in rows:
        out += ["  <order>", "    <order_id>%s</order_id>" % oid,
                "    <customer>%s</customer>" % cust,
                "    <product>%s</product>" % prod,
                "    <quantity>%d</quantity>" % qty,
                "    <unit_price>%.2f</unit_price>" % price,
                "    <currency>%s</currency>" % cur,
                "    <ordered_at>%s</ordered_at>" % when, "  </order>"]
    out.append("</orders>")
    return "\n".join(out) + "\n"


def orders_csv(rows):
    out = [",".join(FIELDS)]
    for row in rows:
        out.append(",".join(str(x) for x in row))
    return "\n".join(out) + "\n"


def stage(name, body):
    path = os.path.join(STAGE, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return path


def value(r):
    return r.get("value") or ""


def rendered(r):
    return rebar_api.render(r)


def no_raw_json(r):
    text = rendered(r)
    return not text.lstrip().startswith('{"status"') and \
        '"status": "done"' not in text


def one_download(r):
    ds = r.get("downloads") or []
    return ds[0] if len(ds) == 1 else {}


def xlsx_text(path):
    with zipfile.ZipFile(path) as zf:
        sheet = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
    return sheet


def docx_text(path):
    with zipfile.ZipFile(path) as zf:
        doc = zf.read("word/document.xml")
    root = ET.fromstring(doc)
    return " ".join(t.text or "" for t in root.iter(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"))


def pdf_text(path):
    raw = open(path, "rb").read()
    if not raw.startswith(b"%PDF-") or b"%%EOF" not in raw[-20:]:
        return ""
    out = []
    for m in re.finditer(rb"\(((?:\\.|[^()])*)\) Tj", raw):
        s = m.group(1).decode("latin-1")
        s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
        out.append(s)
    return "\n".join(out)


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


p_xml = stage("orders.xml", orders_xml(ROWS))
ctl = tool_ctl.ToolCtl(user="alice", data=os.path.join(ROOT, "data"))
exp_dir = os.path.join(ctl.data, "exports")
r = ctl.handle("Read that", files=[("orders.xml", p_xml)])
gate("upload is readable before exporting",
     r.get("status") == "done" and "8 <order> records" in value(r),
     value(r)[:100])

# --- 1. export all: the raw rows, in every named format --------------------
r = ctl.handle("export all as excel")
d = one_download(r)
gate("export all as excel answers and offers the file",
     r.get("status") == "done" and d.get("format") == "xlsx"
     and os.path.isfile(d.get("path") or "") and d.get("label"),
     json.dumps(d)[:160])
sheet = xlsx_text(d["path"]) if d.get("path") else ""
gate("xlsx re-opens with the header and every order id",
     all(x in sheet for x in FIELDS) and "SO-1001" in sheet
     and "SO-1008" in sheet, sheet[:120])

r = ctl.handle("export all as csv")
d = one_download(r)
rows = csv_rows(d["path"]) if d.get("path") else []
gate("csv re-opens with the header and 8 rows",
     rows and rows[0] == list(FIELDS) and len(rows) == 9
     and rows[1][0] == "SO-1001", str(rows[:2])[:140])

r = ctl.handle("export all as json")
d = one_download(r)
payload = json.load(open(d["path"])) if d.get("path") else {}
gate("json re-opens with headers and 8 rows",
     payload.get("headers") == list(FIELDS)
     and len(payload.get("rows") or []) == 8, str(payload)[:120])

r = ctl.handle("export all as markdown")
d = one_download(r)
md = open(d["path"], encoding="utf-8").read() if d.get("path") else ""
gate("markdown re-opens as a table with every row",
     "| order_id |" in md and "| SO-1001 |" in md and "| SO-1008 |" in md,
     md[:100].replace("\n", " / "))

r = ctl.handle("export all as word")
d = one_download(r)
doc = docx_text(d["path"]) if d.get("path") else ""
gate("docx is a valid package with the rows in it",
     d.get("format") == "docx" and "SO-1001" in doc
     and "SO-1008" in doc and "order_id" in doc, doc[:120])

r = ctl.handle("export all as pages")
d = one_download(r)
ptext = pdf_text(d["path"]) if d.get("path") else ""
gate("pages maps to a readable paginated PDF",
     d.get("format") == "pdf" and "SO-1001" in ptext
     and ".pages file is not produced" in value(r),
     ptext[:100].replace("\n", " / "))

r = ctl.handle("export")
d = one_download(r)
gate("a bare export defaults to the spreadsheet",
     d.get("format") == "xlsx" and "Excel" in value(r),
     value(r)[:120])

# --- 2. export a summary, not the rows -------------------------------------
r = ctl.handle("export average of sales and average per country as pdf")
d = one_download(r)
ptext = pdf_text(d["path"]) if d.get("path") else ""
gate("multi-metric summary is one PDF",
     d.get("format") == "pdf" and "Average order value" in ptext
     and "not available: no country" in ptext,
     ptext[:200].replace("\n", " / "))
gate("summary does not contain raw rows",
     "SO-1001" not in ptext and "Acme Corp" not in ptext, ptext[:120])
gate("missing field is refused in the answer text",
     "no country field" in value(r) or "no such field" in value(r),
     value(r)[:160])

r = ctl.handle("export average sales as spreadsheet")
d = one_download(r)
sheet = xlsx_text(d["path"]) if d.get("path") else ""
gate("summary spreadsheet holds averages, not rows",
     d.get("format") == "xlsx" and "Average" in sheet
     and "SO-1001" not in sheet, sheet[:160])

# a summary table reads like the on-screen one: highest value first, so the
# biggest group is not buried between two alphabetical neighbours
r = ctl.handle("export average sales as csv")
d = one_download(r)
rows = csv_rows(d["path"]) if d.get("path") else []
vals = []
for row in rows[1:]:
    try:
        vals.append(float(str(row[2]).replace(",", "")))
    except (IndexError, ValueError):
        pass
gate("summary rows are ordered by value, highest first",
     len(vals) >= 2 and vals == sorted(vals, reverse=True), str(rows)[:200])

r = ctl.handle("export average per country as csv")
d = one_download(r)
rows = csv_rows(d["path"]) if d.get("path") else []
gate("a summary with no matching dimension refuses honestly",
     any("not available: no country field" in ",".join(row)
         for row in rows), str(rows)[:160])

# --- 2b. a record list is a source too -------------------------------------
ctl.handle("add milk to my shopping list")
r = ctl.handle("list my shopping list")
gate("record list is answerable before exporting",
     r.get("status") == "done" and bool(r.get("records")),
     json.dumps(r)[:120])
r = ctl.handle("export this list as json")
d = one_download(r)
payload = json.load(open(d["path"])) if d.get("path") else {}
gate("a record list exports its records",
     payload.get("headers") and any(
         "milk" in " ".join(str(c) for c in row).lower()
         for row in payload.get("rows") or []),
     str(payload)[:160])

# --- 2c. an uploaded CSV is a data file like the XML -----------------------
p_csv = stage("orders.csv", orders_csv(ROWS))
ctl.handle("Read that file", files=[("orders.csv", p_csv)])
r = ctl.handle("export all as json")
d = one_download(r)
payload = json.load(open(d["path"])) if d.get("path") else {}
gate("CSV upload exports the same 8 records",
     payload.get("headers") == list(FIELDS)
     and len(payload.get("rows") or []) == 8, str(payload)[:120])

# --- 3. source: database table and the last list ---------------------------
# a separate workspace: an uploaded file deliberately outranks a database in
# the same one, and this section is about the database source
ctl_db = tool_ctl.ToolCtl(user="carol", data=os.path.join(ROOT, "dbdata"))
dbpath = os.path.join(ROOT, "shop.db")
conn = sqlite3.connect(dbpath)
conn.execute("create table orders (order_id text, country text, "
             "amount real, ordered_at text)")
conn.executemany("insert into orders values (?,?,?,?)", [
    ("A1", "UY", 100.0, "2026-01-02"), ("A2", "UY", 50.0, "2026-02-02"),
    ("A3", "US", 200.0, "2026-01-05"), ("A4", "US", 25.0, "2026-03-05")])
conn.commit()
conn.close()
r = ctl_db.handle("connect database %s" % dbpath)
gate("database connects", r.get("status") == "done", rendered(r)[:80])

r = ctl_db.handle("how much sales by country")
gate("grouped database answer is a list to export",
     r.get("status") == "done" and "US" in rendered(r)
     and "UY" in rendered(r), rendered(r)[:100])
r = ctl_db.handle("export this list as xlsx")
d = one_download(r)
sheet = xlsx_text(d["path"]) if d.get("path") else ""
gate("'this list' exports the grouped result, not raw rows",
     "US" in sheet and "225" in sheet and "<t>A3</t>" not in sheet,
     sheet[:160])

r = ctl_db.handle("export the orders table as csv")
d = one_download(r)
rows = csv_rows(d["path"]) if d.get("path") else []
gate("a named database table exports all its rows",
     rows and rows[0] == ["order_id", "country", "amount", "ordered_at"]
     and len(rows) == 5 and any(r0[0] == "A4" for r0 in rows[1:]),
     str(rows[:2])[:140])

r = ctl_db.handle("export average sales by country as csv")
d = one_download(r)
rows = csv_rows(d["path"]) if d.get("path") else []
gate("database summary is per country, not raw",
     any(row and row[1] == "US" and row[2] == "112.50" for row in rows)
     and any(row and row[1] == "UY" and row[2] == "75.00" for row in rows)
     and not any("A3" in ",".join(row) for row in rows), str(rows)[:200])

r = ctl_db.handle("export all as csv")
d = one_download(r)
rows = csv_rows(d["path"]) if d.get("path") else []
gate("'export all' after a summary goes back to the raw table",
     any(row and row[0] == "A1" for row in rows)
     and len(rows) == 5, str(rows[:2])[:140])

# --- 4. nothing to export is an honest abstain -----------------------------
ctl2 = tool_ctl.ToolCtl(user="bob", data=os.path.join(ROOT, "empty"))
r = ctl2.handle("export all as excel")
gate("export with no source abstains instead of inventing data",
     r.get("status") == "abstain" and "nothing to export" in json.dumps(r),
     json.dumps(r)[:160])

# --- 5. every answer is prose, and every download is a real file -----------
asked = ["export all as excel", "export all as csv", "export all as json",
         "export all as markdown", "export all as word",
         "export all as pages", "export",
         "export average of sales and average per country as pdf",
         "export average sales as spreadsheet",
         "export average per country as csv",
         "export this list as xlsx", "export the orders table as csv"]
bad = [q for q in asked if not no_raw_json(ctl.handle(q))]
gate("export answers never render raw JSON", bad == [], str(bad))
missing = []
for name in os.listdir(exp_dir):
    path = os.path.join(exp_dir, name)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        missing.append(name)
gate("every generated export exists and is non-empty",
     missing == [] and len(os.listdir(exp_dir)) >= 10,
     "%d files, missing %s" % (len(os.listdir(exp_dir)), missing))

print("\n%s: %d" % ("EXPORT-DONE" if not FAIL else "EXPORT-FAIL", FAIL))
sys.exit(1 if FAIL else 0)
