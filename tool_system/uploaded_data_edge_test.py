#!/usr/bin/env python3
"""Uploaded XML/CSV edge cases: the shapes real exports arrive in.

Every case gets its own data root, so one upload cannot leak into the next.
Each gate holds one edge that used to be read wrongly:

  1. XML      - namespaces, uppercase tags, attributes, entities,
                self-closing fields, a root that is the one record.
  2. CSV      - BOM, semicolon separator, CRLF, quoted commas.
  3. numbers  - thousands separators, currency symbols, signs, parentheses,
                zero, blank and a decimal comma.
  4. empty    - an empty or header-only file refuses instead of reaching
                the web, and still reads as a summary.
  5. missing  - a metric or dimension the file does not hold is refused by
                name, never replaced by another column.
  6. ids      - a prefix does not claim a longer id, duplicates are said.
  7. read     - "read it", "what's in it", "show me that file" and
                "read that again" all read the received file.
  8. fresh    - the newest upload wins, including several in one turn.
  9. dates    - a written date is placed in its period; an ambiguous slash
                date keeps its readable label instead of being guessed.
 10. text     - a .txt invoice (labelled figures), a delimited .txt table and
                a Markdown table are records; prose Markdown is not.
 11. as-of    - overdue days count from a stated reference day.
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
                    "rebar_uploaded_data_edge_test")
STAGE = os.path.join(ROOT, "stage")
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(ROOT, "organ"))
os.environ["TMPDIR"] = os.path.join(ROOT, "tmp")
os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(
    p for p in (os.environ.get("REBAR_MCP_ALLOWED_ROOTS", ""), ROOT) if p)

import rebartools.tool_ctl as tool_ctl  # noqa: E402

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
    ("SO-100", "Acme Corp", "Widget A", 2, 19.99, "USD", "2026-11-01"),
    ("SO-1001", "Beta LLC", "Gadget B", 1, 249.50, "USD", "2026-11-02"),
]
FIELDS = ("order_id", "customer", "product", "quantity", "unit_price",
          "currency", "ordered_at")
_count = [0]


def fresh():
    """A ToolCtl with its own data root, and a web spy that records a miss."""
    _count[0] += 1
    ctl = tool_ctl.ToolCtl(user="alice",
                           data=os.path.join(ROOT, "data%d" % _count[0]))
    ctl._auto_web = True
    web = []

    def _web_lookup(*a, **k):
        web.append(a)
        return {"status": "done", "tool": "web",
                "value": "IRRELEVANT WEB RESULT"}

    ctl._web_lookup = _web_lookup
    return ctl, web


def stage(name, body):
    path = os.path.join(STAGE, name)
    with open(path, "wb") as fh:
        fh.write(body if isinstance(body, bytes) else body.encode("utf-8"))
    return path


def value(r):
    return (r or {}).get("value") or ""


def upload(ctl, name, body, ask="Read that"):
    return ctl.handle(ask, files=[(name, stage(name, body))])


def ask(ctl, text):
    return ctl.handle(text)


def rows_xml(rows, root="orders", record="order", template=None):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<%s>" % root]
    for row in rows:
        out.append("  <%s>" % record)
        for field, val in zip(FIELDS, row):
            out.append("    <%s>%s</%s>" % (field, val, field))
        out.append("  </%s>" % record)
    out.append("</%s>" % root)
    return "\n".join(out) + "\n"


def rows_csv(rows):
    return (",".join(FIELDS) + "\n"
            + "\n".join(",".join(str(x) for x in row) for row in rows) + "\n")


# --- 1. XML shapes ---------------------------------------------------------
NS = "http://example.com/orders"
ns_body = rows_xml(ROWS).replace("<orders>", '<orders xmlns="%s">' % NS)
ctl, web = fresh()
upload(ctl, "ns.xml", ns_body)
r = ask(ctl, "Total sales?")
gate("namespaced XML: business query reads the fields",
     r.get("status") == "done" and r.get("tool") == "docs"
     and "| USD | 289.48 | 2 |" in value(r), value(r)[:120])
gate("namespaced XML: no web misroute", web == [], str(web))

upper = rows_xml(ROWS).replace("<orders>", "<ORDERS>").replace(
    "</orders>", "</ORDERS>")
for field in FIELDS:
    upper = upper.replace("<%s>" % field, "<%s>" % field.upper()).replace(
        "</%s>" % field, "</%s>" % field.upper())
upper = upper.replace("<order>", "<ORDER>").replace("</order>", "</ORDER>")
ctl, web = fresh()
upload(ctl, "upper.xml", upper)
r = ask(ctl, "Average sales?")
gate("uppercase tags and fields",
     r.get("status") == "done" and "| USD | 144.74 | 2 |" in value(r),
     value(r)[:120])

attrs = ('<orders>'
         '<order id="SO-1" customer="Acme" quantity="2" unit_price="10" '
         'currency="USD" ordered_at="2026-11-01"/>'
         '<order id="SO-2" customer="Beta" quantity="1" unit_price="5" '
         'currency="USD" ordered_at="2026-11-02"/>'
         '</orders>')
ctl, web = fresh()
upload(ctl, "attrs.xml", attrs)
r = ask(ctl, "Total sales?")
gate("attributes count as fields",
     r.get("status") == "done" and "| USD | 25.00 | 2 |" in value(r),
     value(r)[:120])
r = ask(ctl, "order SO-2")
gate("attributes answer an id lookup", "Record SO-2" in value(r),
     value(r)[:120])

entities = ("<orders><order><order_id>SO-9</order_id>"
            "<customer>Tom &amp; Jerry &lt;Ltd&gt;</customer>"
            "<product>W&#105;dget</product><quantity>2</quantity>"
            "<unit_price>10</unit_price><currency>USD</currency>"
            "<ordered_at>2026-11-01</ordered_at></order></orders>")
ctl, web = fresh()
r = upload(ctl, "entities.xml", entities)
gate("XML entities are decoded",
     r.get("status") == "done"
     and "Tom & Jerry <Ltd>" in value(r) and "Widget" in value(r),
     value(r)[:140])

self_closing = ("<orders><order><order_id>SO-1</order_id><customer/>"
                "<quantity>2</quantity><unit_price>10</unit_price>"
                "<currency>USD</currency>"
                "<ordered_at>2026-11-01</ordered_at></order></orders>")
ctl, web = fresh()
r = upload(ctl, "self.xml", self_closing)
gate("self-closing fields read as empty, not fatal",
     r.get("status") == "done" and "order_id" in value(r)
     and "customer" in value(r), value(r)[:140])

single = ("<order><order_id>SO-7</order_id><customer>Acme</customer>"
          "<quantity>2</quantity><unit_price>10</unit_price>"
          "<currency>USD</currency><ordered_at>2026-11-01</ordered_at>"
          "</order>")
ctl, web = fresh()
r = upload(ctl, "single.xml", single)
gate("a root that is the record reads as one record",
     r.get("status") == "done" and "1 <order> record" in value(r),
     value(r)[:140])
r = ask(ctl, "Average sales?")
gate("and it answers business queries",
     r.get("status") == "done" and "| USD | 20.00 | 1 |" in value(r),
     value(r)[:120])

# --- 2. CSV shapes ---------------------------------------------------------
ctl, web = fresh()
upload(ctl, "bom.csv", b"\xef\xbb\xbf" + rows_csv(ROWS).encode())
r = ask(ctl, "order SO-1001")
gate("UTF-8 BOM does not hide the first column",
     "order_id=SO-1001" in value(r) and "customer=Beta LLC" in value(r),
     value(r)[:120])

ctl, web = fresh()
upload(ctl, "semi.csv", rows_csv(ROWS).replace(",", ";"))
r = ask(ctl, "Total sales?")
gate("semicolon-separated CSV reads as columns",
     r.get("status") == "done" and "| USD | 289.48 | 2 |" in value(r),
     value(r)[:120])

ctl, web = fresh()
upload(ctl, "crlf.csv", rows_csv(ROWS).replace("\n", "\r\n"))
r = ask(ctl, "Average sales?")
gate("CRLF line endings", r.get("status") == "done"
     and "| USD | 144.74 | 2 |" in value(r), value(r)[:120])

quoted = ('order_id,customer,product,quantity,unit_price,currency,ordered_at\n'
          'SO-1,"Acme, Inc.","Widget, A",2,"1,019.99",USD,2026-11-01\n')
ctl, web = fresh()
upload(ctl, "quoted.csv", quoted)
r = ask(ctl, "Total sales?")
gate("quoted commas stay inside their cell",
     r.get("status") == "done" and "| USD | 2,039.98 | 1 |" in value(r),
     value(r)[:120])
r = ask(ctl, "Top customer by order value")
gate("and the quoted name is kept whole", "Acme, Inc." in value(r),
     value(r)[:120])

# --- 3. numbers ------------------------------------------------------------
nums = ('order_id,customer,quantity,unit_price,currency,ordered_at\n'
        'SO-1,Acme,2,"$1,234.50",USD,2026-11-01\n'
        'SO-2,Beta,1,"-$50.00",USD,2026-11-02\n'
        'SO-3,Gamma,1,"(25.00)",USD,2026-11-03\n'
        'SO-4,Delta,1,0,USD,2026-11-04\n'
        'SO-5,Eps,1,,USD,2026-11-05\n'
        'SO-6,Zeta,1,"€ 12,50",EUR,2026-11-06\n')
ctl, web = fresh()
upload(ctl, "nums.csv", nums)
r = ask(ctl, "Total sales?")
gate("money forms: $, negative, parentheses, zero, blank",
     r.get("status") == "done"
     and "| USD | 2,394.00 | 4 |" in value(r), value(r)[:160])
gate("a decimal comma reads as cents, not thousands",
     "| EUR | 12.50 | 1 |" in value(r), value(r)[:160])

# --- 4. empty files --------------------------------------------------------
ctl, web = fresh()
upload(ctl, "empty.csv", "")
r = ask(ctl, "Read that")
gate("an empty CSV still reads as a summary",
     r.get("status") == "done" and "holds no records" in value(r),
     value(r)[:120])
r = ask(ctl, "Average sales?")
gate("an empty file refuses instead of reaching the web",
     r.get("status") == "abstain" and r.get("tool") == "docs"
     and "empty.csv holds no records" in json.dumps(r) and web == [],
     json.dumps(r)[:160])

ctl, web = fresh()
upload(ctl, "honly.csv", ",".join(FIELDS) + "\n")
r = ask(ctl, "Total sales?")
gate("a header-only file refuses by name",
     r.get("status") == "abstain" and "honly.csv holds no records"
     in json.dumps(r) and web == [], json.dumps(r)[:160])

ctl, web = fresh()
r = upload(ctl, "empty.xml", "", ask="Read that file")
gate("an empty XML file is refused as not well-formed",
     r.get("status") == "abstain"
     and "not well-formed XML" in json.dumps(r), json.dumps(r)[:140])

ctl, web = fresh()
upload(ctl, "good.csv", rows_csv(ROWS))
upload(ctl, "empty.csv", "")
r = ask(ctl, "Average sales?")
gate("an empty newest upload shadows the older file",
     r.get("status") == "abstain" and "empty.csv holds no records"
     in json.dumps(r) and web == [], json.dumps(r)[:160])

ctl, web = fresh()
upload(ctl, "good.csv", rows_csv(ROWS))
upload(ctl, "broken.xml", "<orders><order>")
r = ask(ctl, "Average sales?")
gate("a broken newest upload shadows the older file",
     r.get("status") == "abstain" and "broken.xml could not be read"
     in json.dumps(r) and web == [], json.dumps(r)[:160])

# --- 5. missing fields -----------------------------------------------------
ctl, web = fresh()
upload(ctl, "noprice.csv",
       "order_id,customer,quantity,currency,ordered_at\n"
       "SO-1,Acme,2,USD,2026-11-01\n")
for text in ("Average sales?", "Total sales?", "Average unit price?"):
    r = ask(ctl, text)
    gate("missing unit_price refused: %s" % text,
         r.get("status") == "done" and r.get("tool") == "docs"
         and "no unit_price field" in value(r) and web == [],
         value(r)[:120])

ctl, web = fresh()
upload(ctl, "nocust.csv",
       "order_id,quantity,unit_price,currency,ordered_at\n"
       "SO-1,2,10,USD,2026-11-01\n")
r = ask(ctl, "Total sales by customer")
gate("missing group column refused by name",
     r.get("status") == "done" and "no customer column to group by"
     in value(r), value(r)[:140])

# --- 6. ids ---------------------------------------------------------------
ids = rows_xml([("SO-100", "Acme", "W", 2, 10, "USD", "2026-11-01"),
                ("SO-1001", "Beta", "G", 3, 5, "USD", "2026-11-02")])
ctl, web = fresh()
upload(ctl, "ids.xml", ids)
r = ask(ctl, "order SO-1001")
gate("a longer id is not claimed by its prefix",
     "order_id=SO-1001" in value(r) and "order_id=SO-100," not in value(r),
     value(r)[:120])
r = ask(ctl, "order SO-100")
gate("the shorter id still answers itself", "order_id=SO-100," in value(r),
     value(r)[:120])

dup = rows_xml([("SO-1", "A", "W", 2, 10, "USD", "2026-11-01"),
                ("SO-1", "B", "G", 3, 5, "USD", "2026-11-02")])
ctl, web = fresh()
upload(ctl, "dup.xml", dup)
r = ask(ctl, "order SO-1")
gate("a duplicate id is answered but said",
     "Record SO-1 (first of 2 with that id)" in value(r), value(r)[:120])

# --- 7. read-that variants -------------------------------------------------
ctl, web = fresh()
upload(ctl, "variants.xml", rows_xml(ROWS))
for text in ("read it", "what's in it", "show me that file",
             "read that again", "summarize it"):
    r = ask(ctl, text)
    gate("reads the received file: %s" % text,
         r.get("status") == "done" and r.get("tool") == "docs"
         and "<order>" in value(r) and web == [],
         value(r)[:100])

# --- 8. filenames and freshness --------------------------------------------
ctl, web = fresh()
upload(ctl, "Ord é r 2026.csv", rows_csv(ROWS))
r = ask(ctl, "Read that")
gate("a filename with spaces and unicode is read",
     r.get("status") == "done" and "Ord é r 2026.csv" in value(r),
     value(r)[:120])
r = ask(ctl, "Average sales?")
gate("and it still answers business queries",
     r.get("status") == "done" and "| USD | 144.74 | 2 |" in value(r),
     value(r)[:120])

ctl, web = fresh()
old = stage("old.csv", rows_csv([("SO-1", "A", "W", 1, 10, "USD",
                                 "2026-11-01")]))
os.utime(old, (1000000000, 1000000000))
ctl.handle("Read that", files=[("old.csv", old)])
new = stage("new.csv", rows_csv([("SO-2", "B", "G", 3, 100, "USD",
                                 "2026-11-02")]))
os.utime(new, (1000000100, 1000000100))
ctl.handle("Read that", files=[("new.csv", new)])
r = ask(ctl, "Total sales?")
gate("the newest upload wins",
     r.get("status") == "done" and "| USD | 300.00 | 1 |" in value(r),
     value(r)[:120])

ctl, web = fresh()
one = stage("one.csv", rows_csv([("SO-1", "A", "W", 1, 10, "USD",
                                 "2026-11-01")]))
two = stage("two.csv", rows_csv([("SO-2", "B", "G", 2, 20, "USD",
                                 "2026-11-02")]))
os.utime(one, (1000000000, 1000000000))
os.utime(two, (1000000100, 1000000100))
r = ctl.handle("Read that", files=[("one.csv", one), ("two.csv", two)])
gate("several files in one turn: the last is 'that'",
     r.get("status") == "done" and "two.csv" in value(r),
     value(r)[:120])

# --- 9. odd dates keep a readable label -------------------------------------
dates = ("order_id,quantity,unit_price,currency,ordered_at\n"
         "SO-1,2,10,USD,01/11/2026\n")
ctl, web = fresh()
upload(ctl, "dates.csv", dates)
r = ask(ctl, "Total sales by month")
gate("a non-ISO date is not sliced into nonsense",
     r.get("status") == "done" and "| 01/11/2026 |" in value(r)
     and "| 01/11/2 |" not in value(r), value(r).replace("\n", " ")[:160])

# --- 10. text and Markdown records -----------------------------------------
ctl, web = fresh()
upload(ctl, "invoice.txt",
       "INVOICE IN-1\nCustomer: Acme\nAmount: 1,000.00\n"
       "Due date: 2026-12-01\n")
r = ask(ctl, "Total amount?")
gate("a .txt invoice is read as labelled records",
     r.get("status") == "done" and "| (none) | 1,000.00 | 1 |" in value(r),
     value(r)[:160])
r = ctl.handle("read that") or {}
gate("a .txt invoice reads back as records, not raw text",
     "holds 1 record with fields:" in value(r)
     and "amount=1,000.00" in value(r), value(r)[:160])

ctl, web = fresh()
upload(ctl, "orders.txt", rows_csv(ROWS))
r = ask(ctl, "Total sales?")
gate("a delimited .txt table is read as columns",
     r.get("status") == "done" and "| USD | 289.48 | 2 |" in value(r),
     value(r)[:160])

ctl, web = fresh()
upload(ctl, "report.md",
       "# Orders\n\n"
       "| order_id | quantity | unit_price | currency |\n"
       "|---|---|---|---|\n"
       "| A-1 | 2 | 100 | USD |\n"
       "| A-2 | 1 | 50 | USD |\n")
r = ask(ctl, "Total sales?")
gate("a Markdown table is arithmetic, not a quotation",
     r.get("status") == "done" and "| USD | 250.00 | 2 |" in value(r),
     value(r)[:160])
r = ctl.handle("read that") or {}
gate("a Markdown table reads back as records, not raw text",
     "holds 2 records with fields:" in value(r)
     and "order_id=A-1" in value(r), value(r)[:160])

ctl, web = fresh()
upload(ctl, "notes.md", "# Notes\n\nPricing was discussed.\n")
gate("prose Markdown is not mistaken for a data table",
     ctl._docs_data_files() == [], ctl._docs_data_files())
r = ctl.handle("read that") or {}
gate("prose Markdown still reads back as a document",
     "First lines:" in value(r) and "Pricing was discussed." in value(r),
     value(r)[:160])

ctl, web = fresh()
upload(ctl, "letter.txt",
       "Dear Acme,\n\nThe quarterly total was 1,234 dollars.\n")
gate("free prose with a number is not read as records",
     ctl._docs_data_files() == [], ctl._docs_data_files())
r = ctl.handle("read that") or {}
gate("free prose reads back as a document",
     "First lines:" in value(r) and "1,234 dollars" in value(r),
     value(r)[:160])

# --- 11. written dates and a stated reference day --------------------------
written = ("order_id,quantity,unit_price,currency,ordered_at\n"
           "SO-1,2,10,USD,12 Nov 2026\n")
ctl, web = fresh()
upload(ctl, "written.csv", written)
r = ask(ctl, "Total sales by quarter")
gate("a written date is placed in its quarter",
     r.get("status") == "done" and "| 2026-Q4 |" in value(r),
     value(r).replace("\n", " ")[:160])

dues = ("invoice_id,amount,due_date\n"
        "IN-1,100,2026-12-01\nIN-2,50,2026-12-20\n")
ctl, web = fresh()
upload(ctl, "dues.csv", dues)
# today is not 2027: only a stated reference day gives these figures
r = ask(ctl, "How many days overdue is each invoice as of 2027-01-01?")
gate("overdue days count from the stated day, not the wall clock",
     r.get("status") == "done" and "| IN-1 | 2026-12-01 | 31 |" in value(r)
     and "| IN-2 | 2026-12-20 | 12 |" in value(r),
     value(r).replace("\n", " ")[:220])

print("\n%s: %d" % ("UPLOADED-DATA-EDGE-DONE" if not FAIL
                    else "UPLOADED-DATA-EDGE-FAIL", FAIL))
sys.exit(1 if FAIL else 0)
