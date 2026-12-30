#!/usr/bin/env python3
"""Uploaded XML/CSV business flow: handle -> inbox -> read -> business answers.

DSH rides an uploaded file as handle text naming a staged copy. The engine
files that copy into documents/inbox, and this suite holds the user-facing
behaviour after it:

  1. intake   - the handle parse keeps the file name and path; the shortened
                ask ("Read that", handle already stripped) keeps working.
  2. read     - "Read that" reads the received file and summarizes it,
                citing its name - not a bare receive ack, and not the web.
  3. search   - the filed XML is answerable from the documents archive.
  4. business - averages, totals, counts, quantities, extremes, rankings,
                groupings, id lookups and honest refusals all come from the
                uploaded records, per currency, never from a database or web.
  5. render   - every answer is human prose, never the raw result JSON.
  6. fresh    - a newer upload outranks the older copy.
  7. honesty  - binary, malformed and missing files refuse by name.

The XML is generated from ROWS, and every expected figure is computed from
ROWS with plain Python, so the parser and the arithmetic are checked against
independent code rather than against each other.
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
                    "rebar_uploaded_xml_test")
STAGE = os.path.join(ROOT, "stage")
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(ROOT, "organ"))
os.environ["TMPDIR"] = os.path.join(ROOT, "tmp")
REBAR_MCP = os.environ.get("REBAR_MCP_HOME") or os.path.normpath(os.path.join(HERE, "..", "..", "rebar-mcp"))
if os.path.isdir(REBAR_MCP) and REBAR_MCP not in sys.path:
    sys.path.insert(0, REBAR_MCP)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-44s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)
os.makedirs(os.environ["TMPDIR"])

# order_id, customer, product, quantity, unit_price, currency, ordered_at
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


def orders_xml(rows, root="orders", record="order"):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<%s>" % root]
    for oid, cust, prod, qty, price, cur, when in rows:
        out += ["  <%s>" % record,
                "    <order_id>%s</order_id>" % oid,
                "    <customer>%s</customer>" % cust,
                "    <product>%s</product>" % prod,
                "    <quantity>%d</quantity>" % qty,
                "    <unit_price>%.2f</unit_price>" % price,
                "    <currency>%s</currency>" % cur,
                "    <ordered_at>%s</ordered_at>" % when,
                "  </%s>" % record]
    out.append("</%s>" % root)
    return "\n".join(out) + "\n"


def stage(name, body):
    path = os.path.join(STAGE, name)
    with open(path, "wb") as fh:
        fh.write(body if isinstance(body, bytes) else body.encode("utf-8"))
    return path


def value(r):
    return r.get("value") or ""


def rendered(r):
    return rebar_api.render(r)


def no_raw_json(r):
    text = rendered(r)
    return not text.lstrip().startswith('{"status"') and \
        '"status": "done"' not in text


def order_values(rows, cur=None):
    return [q * p for _o, _c, _pr, q, p, c, _w in rows
            if cur is None or c == cur]


def money(v, cur):
    return "%s %.2f" % (cur, v)


p_xml = stage("orders.xml", orders_xml(ROWS))
# the inbox keeps the staged mtime: make the first upload unambiguously the
# older one so the fresh-file check below is not a filesystem-timestamp race
os.utime(p_xml, (1000000000, 1000000000))
size = os.path.getsize(p_xml)

# --- 1. file intake keeps the path, and the shortened ask survives ---
HANDLE = ('[File "orders.xml" (%d bytes, sha256:%s): verbatim read-only copy '
          'saved at "%s". Read that path with your file tools when its contents '
          'are needed; copy it to a writable location before modifying it.]'
          % (size, "a" * 64, p_xml))
found = rebar_api.FILE_HANDLE_RE.findall(HANDLE)
gate("handle keeps name and path",
     bool(found) and found[0][0] == "orders.xml" and found[0][2] == p_xml,
     str(found)[:120])
clean = rebar_api.FILE_HANDLE_RE.sub("", HANDLE + "\nRead that").strip()
gate("handle stripped leaves 'Read that'", clean == "Read that", repr(clean))

from rebar_mcp_server import testing as engine_testing  # noqa: E402

ctl = engine_testing.engine_ctl(user="alice", data=os.path.join(ROOT, "data"))
inbox_dir = os.path.join(ctl.data, "documents", "inbox")

# spies: a file-backed answer must never leave for a database or the web
db_calls, web_calls = [], []
_orig_db = ctl._database_command


def _db_spy(text, low):
    got = _orig_db(text, low)
    if got is not None:         # it is asked first, and says when a message is not its own
        db_calls.append(text)
    return got


ctl._database_command = _db_spy
ctl._auto_web = True


def _web_lookup(*a, **k):
    web_calls.append(a)
    return {"status": "done", "tool": "web", "value": "IRRELEVANT WEB RESULT"}


ctl._web_lookup = _web_lookup

# --- 2. read that (no file word), then later from the inbox ---
r = ctl.turn("Read that", files=[("orders.xml", p_xml)])
val = json.dumps(r.get("value") or "")
gate("'Read that' answers from the XML",
     r.get("status") == "done" and r.get("tool") == "docs"
     and "orders.xml" in val and "8 <order> records" in val,
     json.dumps(r)[:200])
gate("read lists the fields",
     all(f in val for f in ("order_id", "unit_price", "currency")),
     val[:160])
gate("read is not 'nothing on record'",
     "nothing on record" not in rendered(r).lower(), rendered(r)[:120])
gate("file filed to inbox",
     os.listdir(inbox_dir) == ["orders.xml"], str(os.listdir(inbox_dir)))

r = ctl.turn("Read that")
gate("later 'Read that' uses the inbox",
     r.get("status") == "done" and "8 <order> records" in value(r),
     json.dumps(r)[:180])

r = ctl.turn("what's in that file")
gate("'what's in that file' reads it",
     r.get("status") == "done" and "8 <order> records" in value(r),
     json.dumps(r)[:180])

r = ctl.turn("Read this")
gate("'Read this' reads it",
     r.get("status") == "done" and "8 <order> records" in value(r),
     json.dumps(r)[:180])

r = ctl.turn("what's in that")
gate("'what's in that' reads it",
     r.get("status") == "done" and "8 <order> records" in value(r),
     json.dumps(r)[:180])

# --- 3. searchable afterwards ---
r = ctl.turn("what is in orders.xml?")
gate("XML searchable from archive",
     r.get("status") == "done" and r.get("tool") == "docs"
     and "unit_price" in value(r) and "orders.xml" in value(r),
     json.dumps(r)[:200])

# --- 4. business operations over the uploaded records ---
checks = []


def check(name, r, needle):
    checks.append((name, r, needle))
    gate(name, r.get("status") == "done" and r.get("tool") == "docs"
         and needle in value(r),
         (needle, value(r)[:160]))


usd = order_values(ROWS, "USD")
eur = order_values(ROWS, "EUR")
check("average sales per currency",
      ctl.turn("Average sales?"),
      "| USD | %s | 6 |" % "{:,.2f}".format(sum(usd) / len(usd)))
gate("average sales also shows EUR",
     "| EUR | %s | 2 |" % "{:,.2f}".format(sum(eur) / len(eur))
     in value(ctl.turn("Average sales?")), "")
r_avg = ctl.turn("Average sales?")
gate("average states count and definition",
     value(r_avg).startswith("| Currency |")
     and "| USD |" in value(r_avg) and "| EUR |" in value(r_avg)
     and "quantity x unit_price" in value(r_avg)
     and "|---|" in value(r_avg),
     value(r_avg).replace("\n", " ")[:220])
gate("average cites no source by default",
     "orders.xml" not in rebar_api.render(r_avg)
     and not r_avg.get("source"),
     rebar_api.render(r_avg)[:160])
r_cite = ctl.turn("Average sales? cite the source")
def cites_source(text):
    # the frame varies with the house voice; the file and its count do not
    return "orders.xml" in text and "(8 order records)" in text

gate("average cites the source when asked",
     cites_source(value(r_cite)),
     value(r_cite).replace("\n", " ")[-120:])
r_where = ctl.turn("Where did you get that?")
gate("'where did you get that' answers with the source",
     r_where.get("status") == "done"
     and cites_source(value(r_where)),
     json.dumps(r_where)[:180])

check("total sales per currency",
      ctl.turn("Total sales?"),
      "| USD | %s | 6 |" % "{:,.2f}".format(sum(usd)))
gate("total sales also shows EUR",
     "| EUR | %s | 2 |" % "{:,.2f}".format(sum(eur))
     in value(ctl.turn("Total sales?")), "")

r = ctl.turn("How many orders?")
gate("number of orders",
     r.get("status") == "done" and "8 order records" in value(r)
     and "orders.xml" not in value(r),
     value(r)[:120])

r = ctl.turn("Quantity sold?")
gate("quantity sold",
     r.get("status") == "done" and "19 units" in value(r)
     and "8 order records" in value(r), value(r)[:120])

check("average unit price",
      ctl.turn("Average unit price?"),
      "| USD | %s | 6 |"
      % "{:,.2f}".format(sum(p for *_x, p, _c, _w in ROWS if _c == "USD") / 6))

check("min order per currency",
      ctl.turn("Min order?"), "| USD | %s |" % "{:,.2f}".format(min(usd)))
check("max order per currency",
      ctl.turn("Max order?"), "| USD | %s |" % "{:,.2f}".format(max(usd)))

top_usd = max({c: sum(q * p for _o, cc, _pr, q, p, cur, _w in ROWS
                     if cur == "USD" and cc == c)
               for c in {row[1] for row in ROWS if row[5] == "USD"}}.items(),
              key=lambda kv: kv[1])
check("top customer by order value",
      ctl.turn("Top customer by order value"),
      "| USD | %s | %s | 1 |" % (top_usd[0], "{:,.2f}".format(top_usd[1])))

top_prod = max({p: sum(q * pr for _o, _c, prod, q, pr, cur, _w in ROWS
                      if cur == "USD" and prod == p)
                for p in {row[2] for row in ROWS if row[5] == "USD"}}.items(),
               key=lambda kv: kv[1])
check("top product by order value",
      ctl.turn("Top product by order value"),
      "| USD | %s | %s | 2 |" % (top_prod[0],
                                "{:,.2f}".format(top_prod[1])))

acme_usd = sum(q * p for _o, c, _pr, q, p, cur, _w in ROWS
               if c == "Acme Corp" and cur == "USD")
check("totals grouped by customer",
      ctl.turn("Total sales by customer"),
      "| USD | Acme Corp | %s | 2 |" % "{:,.2f}".format(acme_usd))

acme_widget = sum(q * p for _o, c, pr, q, p, cur, _w in ROWS
                  if c == "Acme Corp" and pr == "Widget A" and cur == "USD")
check("totals grouped by two dimensions",
      ctl.turn("Total sales by customer and product"),
      "| USD | Acme Corp | Widget A | %s | 2 |"
      % "{:,.2f}".format(acme_widget))

acme_values = [q * p for _o, c, _pr, q, p, cur, _w in ROWS
               if c == "Acme Corp" and cur == "USD"]
check("average sales by customer splits each currency",
      ctl.turn("Average sales by customer"),
      "| USD | Acme Corp | %s | 2 |"
      % "{:,.2f}".format(sum(acme_values) / len(acme_values)))

nov_usd = sum(q * p for _o, _c, _pr, q, p, cur, w in ROWS
              if cur == "USD" and w.startswith("2026-11"))
r_month = ctl.turn("Total sales by month")
gate("totals grouped by month",
     r_month.get("status") == "done" and "| 2026-11 |" in value(r_month)
     and "| USD | 2026-11 | %s |" % "{:,.2f}".format(nov_usd) in value(r_month)
     and "| 2026-12 |" in value(r_month),
     value(r_month).replace("\n", " ")[:200])

r = ctl.turn("Count by currency")
gate("count by currency",
     r.get("status") == "done" and "| USD | 6 |" in value(r)
     and "| EUR | 2 |" in value(r), value(r).replace("\n", " ")[:160])

# --- 4b. table ordering: the metric decides, not the currency name ---
def listed(t, cell):
    return t.find(cell)


r_o = ctl.turn("Average sales?")
gate("average sales ranks the highest average first",
     listed(value(r_o), "| USD |") < listed(value(r_o), "| EUR |"),
     value(r_o).replace("\n", " ")[:160])
r_o = ctl.turn("Average unit price?")
gate("average unit price ranks the highest average first",
     listed(value(r_o), "| EUR |") < listed(value(r_o), "| USD |"),
     value(r_o).replace("\n", " ")[:160])
r_o = ctl.turn("Total sales?")
gate("totals rank the highest total first",
     listed(value(r_o), "| USD |") < listed(value(r_o), "| EUR |"),
     value(r_o).replace("\n", " ")[:160])
gate("month totals are chronological",
     listed(value(r_month), "| 2026-11 |") < listed(value(r_month),
                                                   "| 2026-12 |"),
     value(r_month).replace("\n", " ")[:160])
r_o = ctl.turn("Average sales alphabetically")
gate("an explicit alphabetical sort is honoured",
     listed(value(r_o), "| EUR |") < listed(value(r_o), "| USD |"),
     value(r_o).replace("\n", " ")[:160])

r_most = ctl.turn("Most sold per currency?")
gate("most sold names the top product by units, not currency totals",
     r_most.get("status") == "done"
     and "| Currency | Product | Units sold | Order value |"
     in value(r_most)
     and "Total order value" not in value(r_most)
     and "| USD | Widget A | 7 |" in value(r_most),
     value(r_most).replace("\n", " ")[:220])

r = ctl.turn("order SO-1001")
gate("single-record lookup by order_id",
     r.get("status") == "done" and "order_id=SO-1001" in value(r)
     and "customer=Acme Corp" in value(r), value(r)[:160])

for ask in ("What is the profit?", "What's the margin?", "Average cost?"):
    r = ctl.turn(ask)
    gate("honest refusal: %s" % ask,
         r.get("status") == "done" and r.get("tool") == "docs"
         and "has no" in value(r) and "won't guess" in value(r)
         and "unit_price" in value(r), value(r)[:180])

# --- 5. rendering: prose, never the raw result envelope ---
bad = [q for q in ("Average sales?", "Total sales?", "How many orders?",
                   "Quantity sold?", "Min order?", "Top customer by order value",
                   "Total sales by month", "Count by currency",
                   "order SO-1001", "What is the profit?")
       if not no_raw_json(ctl.turn(q))]
gate("business answers never render raw JSON", bad == [], str(bad))
db_like = {"status": "done", "answer": "Average sales: 287.14285714285717",
           "tool": "databases",
           "evidence": [{"tool": "databases", "sql": 'SELECT AVG("amount")'}]}
gate("databases result renders its prose", no_raw_json(db_like)
     and "Average sales: 287" in rendered(db_like),
     rendered(db_like)[:100])
db_query = {"status": "done", "tool": "databases", "action": "query",
            "answer": "Total sales: 42.00", "records": [],
            "evidence": [{"tool": "databases"}]}
gate("databases query keeps its prose",
     no_raw_json(db_query) and "Total sales: 42.00" in rendered(db_query),
     rendered(db_query)[:100])

# --- 5b. the same business answers over an uploaded CSV ---
def orders_csv(rows):
    out = [",".join(FIELDS)]
    for row in rows:
        out.append(",".join(str(x) for x in row))
    return "\n".join(out) + "\n"


p_csv = stage("orders.csv", orders_csv(ROWS))
r = ctl.turn("Read that file", files=[("orders.csv", p_csv)])
gate("CSV read summarizes records",
     r.get("status") == "done" and "8 records" in value(r)
     and "unit_price" in value(r), value(r)[:160])
r = ctl.turn("Total sales?")
gate("CSV total sales per currency",
     r.get("status") == "done"
     and "| USD | %s | 6 |" % "{:,.2f}".format(sum(usd)) in value(r)
     and "| EUR | %s | 2 |" % "{:,.2f}".format(sum(eur)) in value(r)
     and "orders.csv" not in value(r), value(r)[:180])
r = ctl.turn("Average unit price?")
gate("CSV average unit price",
     r.get("status") == "done"
     and "| USD | %s | 6 |"
     % "{:,.2f}".format(sum(p for *_x, p, _c, _w in ROWS if _c == "USD") / 6)
     in value(r), value(r)[:160])

# --- 6. fresh file precedence ---
FRESH = [("SO-2001", "Fresh Co", "New Widget", 2, 100.00, "USD", "2027-01-01"),
         ("SO-2002", "Fresh Co", "New Widget", 1, 50.00, "USD", "2027-01-02")]
p_fresh = stage("orders2.xml", orders_xml(FRESH))
ctl.turn("Read that file", files=[("orders2.xml", p_fresh)])
r = ctl.turn("Total sales?")
fresh_total = sum(order_values(FRESH, "USD"))
gate("fresh upload outranks the older copy",
     r.get("status") == "done"
     and "| USD | %s | 2 |" % "{:,.2f}".format(fresh_total) in value(r)
     and "orders2.xml" not in value(r), value(r)[:200])
r = ctl.turn("Average sales?")
gate("fresh upload owns the average too",
     r.get("status") == "done"
     and "| USD | %s | 2 |" % "{:,.2f}".format(fresh_total / len(FRESH))
     in value(r), value(r)[:200])

# --- 7. nothing file-backed ever left for a database or the web ---
gate("no database misroute", db_calls == [], str(db_calls))
gate("no web misroute", web_calls == [], str(web_calls))

# --- 8. honesty: binary, malformed, missing ---
p_bin = stage("scan.dat", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
r = ctl.turn("Read that file", files=[("scan.dat", p_bin)])
gate("binary file refuses honestly",
     r.get("status") == "abstain" and "binary" in json.dumps(r).lower(),
     json.dumps(r)[:180])

p_bad = stage("broken.xml", "<orders><order><unit_price>12</order>\n")
r = ctl.turn("Read that file", files=[("broken.xml", p_bad)])
gate("malformed XML refuses honestly",
     r.get("status") == "abstain" and "not well-formed XML" in json.dumps(r),
     json.dumps(r)[:180])

p_gone = os.path.join(STAGE, "gone.xml")
r = ctl.turn("Read that file", files=[("gone.xml", p_gone)])
gate("missing file refuses honestly",
     r.get("status") == "abstain" and "gone.xml" in json.dumps(r),
     json.dumps(r)[:180])

print("\n%s: %d" % ("UPLOADED-XML-DONE" if not FAIL else "UPLOADED-XML-FAIL",
                    FAIL))
sys.exit(1 if FAIL else 0)
