#!/usr/bin/env python3
"""Uploaded XML flow: handle -> inbox -> read back -> searchable -> average.

DSH rides an uploaded file as handle text naming a staged copy. The engine
files that copy into documents/inbox, and this suite holds the user-facing
behaviour after it:

  1. intake   - the handle parse keeps the file name and path; the file lands
                in the inbox.
  2. read     - "read that file" reads the received file and summarizes it,
                citing its name - not a bare receive ack, and not the web.
  3. search   - the filed XML is answerable from the documents archive.
  4. average  - "average sale?" is computed from the records, per currency,
                with the record count and the definition stated; the web is
                never consulted while the archive holds the data.
  5. honesty  - binary, malformed and missing files refuse by name.

The XML is generated from ROWS, and the expected averages are computed from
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

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-40s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)
os.makedirs(os.environ["TMPDIR"])

# order_id, customer, product, quantity, unit_price, currency
ROWS = [
    ("SO-1001", "Acme Corp", "Widget A", 2, 19.99, "USD"),
    ("SO-1002", "Beta LLC", "Gadget B", 1, 249.50, "USD"),
    ("SO-1003", "Acme Corp", "Widget A", 5, 19.99, "USD"),
    ("SO-1004", "Gamma Inc", "Widget C", 3, 12.25, "USD"),
    ("SO-1005", "Delta Ltd", "Gadget B", 2, 249.50, "USD"),
    ("SO-1006", "Beta LLC", "Support plan", 1, 99.00, "USD"),
    ("SO-1007", "Euro GmbH", "Widget A", 4, 18.00, "EUR"),
    ("SO-1008", "Euro GmbH", "Gadget B", 1, 220.00, "EUR"),
]
FIELDS = ("order_id", "customer", "product", "quantity", "unit_price",
          "currency", "ordered_at")


def orders_xml(rows):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<orders>"]
    for i, (oid, cust, prod, qty, price, cur) in enumerate(rows):
        out += ["  <order>",
                "    <order_id>%s</order_id>" % oid,
                "    <customer>%s</customer>" % cust,
                "    <product>%s</product>" % prod,
                "    <quantity>%d</quantity>" % qty,
                "    <unit_price>%.2f</unit_price>" % price,
                "    <currency>%s</currency>" % cur,
                "    <ordered_at>2026-11-%02d</ordered_at>" % (i + 1),
                "  </order>"]
    out.append("</orders>")
    return "\n".join(out) + "\n"


def stage(name, body):
    path = os.path.join(STAGE, name)
    with open(path, "wb") as fh:
        fh.write(body if isinstance(body, bytes) else body.encode("utf-8"))
    return path


p_xml = stage("orders.xml", orders_xml(ROWS))
size = os.path.getsize(p_xml)

# --- 1. file intake keeps the path ---
HANDLE = ('[File "orders.xml" (%d bytes, sha256:%s): verbatim read-only copy '
          'saved at "%s". Read that path with your file tools when its contents '
          'are needed; copy it to a writable location before modifying it.]'
          % (size, "a" * 64, p_xml))
found = rebar_api.FILE_HANDLE_RE.findall(HANDLE)
gate("handle keeps name and path",
     bool(found) and found[0][0] == "orders.xml" and found[0][2] == p_xml,
     str(found)[:120])
clean = rebar_api.FILE_HANDLE_RE.sub("", HANDLE + "\nRead that file").strip()
gate("handle stripped from the ask", clean == "Read that file", repr(clean))

ctl = tool_ctl.ToolCtl(user="alice", data=os.path.join(ROOT, "data"))
inbox_dir = os.path.join(ctl.data, "documents", "inbox")

# --- 2. read that file ---
r = ctl.handle("Read that file", files=[("orders.xml", p_xml)])
val = json.dumps(r.get("value") or "")
gate("read answers from the XML",
     r.get("status") == "done" and r.get("tool") == "docs"
     and "orders.xml" in val and "8 <order> records" in val,
     json.dumps(r)[:200])
gate("read lists the fields",
     all(f in val for f in ("order_id", "unit_price", "currency")),
     val[:160])
gate("file filed to inbox",
     os.listdir(inbox_dir) == ["orders.xml"], str(os.listdir(inbox_dir)))

# a later turn carries no handle: the inbox copy is what "that file" means
r = ctl.handle("Read that file")
gate("later read uses the inbox",
     r.get("status") == "done"
     and "8 <order> records" in json.dumps(r.get("value") or ""),
     json.dumps(r)[:180])

# --- 3. searchable afterwards ---
r = ctl.handle("what is in orders.xml?")
src = json.dumps(r.get("source") or "")
gate("XML searchable from archive",
     r.get("status") == "done" and r.get("tool") == "docs"
     and "unit_price" in json.dumps(r.get("value") or "")
     and "orders.xml" in src, json.dumps(r)[:200])

# --- 4. average sale, with the web armed and never used ---
web_calls = []


def _web_lookup(*a, **k):
    web_calls.append(a)
    return {"status": "done", "tool": "web", "value": "IRRELEVANT WEB RESULT"}


ctl._auto_web = True
ctl._web_lookup = _web_lookup
r = ctl.handle("Average sale?")
val = r.get("value") or ""
usd = [q * p for _o, _c, _pr, q, p, cur in ROWS if cur == "USD"]
eur = [q * p for _o, _c, _pr, q, p, cur in ROWS if cur == "EUR"]
exp_usd = sum(usd) / len(usd)
exp_eur = sum(eur) / len(eur)
gate("average sale computed per currency",
     r.get("status") == "done" and r.get("tool") == "docs"
     and ("USD %.2f" % exp_usd) in val and ("EUR %.2f" % exp_eur) in val,
     val.replace("\n", " ")[:220])
gate("average states count and definition",
     "over 6 of 8" in val and "over 2 of 8" in val
     and "quantity x unit_price" in val and "orders.xml" in
     json.dumps(r.get("source") or ""), val.replace("\n", " ")[:260])
gate("average never calls web", web_calls == [], str(web_calls))

# --- 5. honesty: binary, malformed, missing ---
p_bin = stage("scan.dat", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
r = ctl.handle("Read that file", files=[("scan.dat", p_bin)])
gate("binary file refuses honestly",
     r.get("status") == "abstain" and "binary" in json.dumps(r).lower(),
     json.dumps(r)[:180])

p_bad = stage("broken.xml", "<orders><order><unit_price>12</order>\n")
r = ctl.handle("Read that file", files=[("broken.xml", p_bad)])
gate("malformed XML refuses honestly",
     r.get("status") == "abstain" and "not well-formed XML" in
     json.dumps(r), json.dumps(r)[:180])

p_gone = os.path.join(STAGE, "gone.xml")
r = ctl.handle("Read that file", files=[("gone.xml", p_gone)])
gate("missing file refuses honestly",
     r.get("status") == "abstain" and "gone.xml" in json.dumps(r),
     json.dumps(r)[:180])

print("\n%s: %d" % ("UPLOADED-XML-DONE" if not FAIL else "UPLOADED-XML-FAIL",
                   FAIL))
sys.exit(1 if FAIL else 0)
