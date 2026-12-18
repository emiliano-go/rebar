#!/usr/bin/env python3
"""Hostile XML is refused end to end, and ordinary XML still answers.

The docs layer reads uploaded XML through a bounded streaming parser
(tools/xml_bounds in rebar-mcp). The unit gates live beside that module; this
suite proves the engine's own path - handle, inbox, docs read - refuses a
deep, entity-expanding or external-entity document with a safe message and
still answers a business question over a large but ordinary file.

Run through run_suites.py (it supplies REBAR_DATA_ROOT), or with
REBAR_MCP_HOME and REBAR_DATA_ROOT set.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_xml_bounds_test")
STAGE = os.path.join(ROOT, "stage")
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(ROOT, "organ"))
os.environ["TMPDIR"] = os.path.join(ROOT, "tmp")

import rebartools.tool_ctl as tool_ctl  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-52s %s %s" % (name, "PASS" if cond else "FAIL",
                          str(detail)[:160]), flush=True)
    if not cond:
        FAIL += 1


shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)
os.makedirs(os.environ["TMPDIR"])

ctl = tool_ctl.ToolCtl(user="alice", data=os.path.join(ROOT, "data"))


def upload(name, body, ask="Read that"):
    path = os.path.join(STAGE, name)
    with open(path, "wb") as fh:
        fh.write(body.encode("utf-8") if isinstance(body, str) else body)
    return ctl.handle(ask, files=[(name, path)])


def value(result):
    return (result or {}).get("value") or ""


def orders_xml(count):
    out = ["<orders>"]
    for i in range(1, count + 1):
        out.append(
            "<order><order_id>SO-%d</order_id><customer>Acme</customer>"
            "<quantity>2</quantity><unit_price>10.00</unit_price>"
            "<currency>USD</currency><ordered_at>2026-11-01</ordered_at>"
            "</order>" % i)
    out.append("</orders>")
    return "".join(out)


# --- 1. a large but ordinary file still answers --------------------------
big = upload("big.xml", orders_xml(3000))
r = ctl.handle("Total sales?")
gate("a large valid XML file is read", big.get("status") == "done",
     big.get("detail") or value(big)[:80])
gate("and its totals are answered",
     r.get("status") == "done" and "60,000.00" in value(r) and "3000" in value(r), value(r)[:120])

# --- 2. depth ------------------------------------------------------------
deep = ("<orders><order><order_id>SO-1</order_id><blob>"
        + "<a>" * 400 + "x" + "</a>" * 400
        + "</blob><quantity>2</quantity><unit_price>10</unit_price>"
          "<currency>USD</currency></order></orders>")
r = upload("deep.xml", deep)
gate("a deeply nested XML upload is refused",
     r.get("status") == "abstain"
     and ("too large or too complex" in (r.get("detail") or "")
          or "deeper" in (r.get("detail") or "")),
     r.get("detail"))

# --- 3. entity expansion -------------------------------------------------
laughs = ['<!DOCTYPE orders [', '<!ENTITY e0 "aaaaaaaaaa">']
for i in range(1, 9):
    laughs.append('<!ENTITY e%d "%s">' % (i, ("&e%d;" % (i - 1)) * 10))
laughs.append(']><orders><order><customer>&e8;</customer></order></orders>')
r = upload("laughs.xml", "".join(laughs))
gate("an entity-expansion XML upload is refused",
     r.get("status") == "abstain"
     and ("too large or too complex" in (r.get("detail") or "")
          or "expansion" in (r.get("detail") or "")),
     r.get("detail"))

# --- 4. external entity: the file is never read --------------------------
secret = os.path.join(ROOT, "secret.txt")
with open(secret, "w") as fh:
    fh.write("TOP-SECRET-CONTENT")
external = ('<!DOCTYPE orders [<!ENTITY x SYSTEM "file://%s">]>'
            "<orders><order><customer>&x;</customer></order></orders>"
            % secret)
r = upload("external.xml", external)
gate("an external-entity XML upload is refused",
     r.get("status") == "abstain", r.get("detail"))
gate("and the referenced file does not leak",
     "TOP-SECRET-CONTENT" not in value(r)
     and "TOP-SECRET-CONTENT" not in (r.get("detail") or ""),
     value(r)[:80])

print("\n%s: %d" % ("XML-BOUNDS-E2E-DONE" if not FAIL
                   else "XML-BOUNDS-E2E-FAIL", FAIL))
sys.exit(1 if FAIL else 0)
