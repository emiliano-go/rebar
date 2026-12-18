#!/usr/bin/env python3
"""Edge cases in documents, web, citations and elaboration follow-ups.

Pins the defects found while probing the surfaces a person actually uses
after an answer:

  A. follow-ups after docs, web and record answers - "explain that again" and
     "go deeper" were searched as subjects; "simpler" after a depth answer
     elaborated the first follow-up's prose instead of the answer;
  B. citation wording variants - "source?", "cite it", "which file",
     "where from" were refused (or offered the web) instead of showing the
     source of the answer just given, and a stale citation could survive an
     intervening refusal;
  C. web offers - with auto-web off, "yes"/"no"/"maybe" did not answer the
     offer, and an old offer could fire on a later "yes";
  D. documents - filenames with spaces/unicode, traversal attempts, missing
     files, binary/malformed uploads, and an oversized text file;
  E. business answers - a table cites nothing by default and names its file
     only when asked.

The docs gates need the rebar-organ binary (REBAR_ORGAN_RS_BIN or the repo
build); they SKIP without it. The web lookup is stubbed: no network here.

Run: python3 tool_system/edge_cases_test.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ["REBAR_TOTEM"] = "0"

TMP = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                   "rebar_edge_cases_test")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
os.environ["REBAR_DATA_ROOT"] = TMP

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import elaboration  # noqa: E402

FAIL = 0


def gate(name, ok, detail=""):
    global FAIL
    print("%-52s %s %s" % (name, "PASS" if ok else "FAIL",
                          str(detail)[:200]), flush=True)
    if not ok:
        FAIL += 1


ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    ROOT, "organ-rs", "target", "release", "rebar-organ")
DOCS = bool(ORGAN and os.path.isfile(ORGAN))
if DOCS:
    os.environ["REBAR_ORGAN_RS_BIN"] = ORGAN

WEB_ANSWER = {
    "status": "done", "tool": "web", "action": "query", "query": "bash",
    "value": ("Bash is a Unix shell. It was written by Brian Fox. "
              "For example, `echo hi` prints hi.\n\n**Sources**\n"
              "[1] https://example.invalid/bash"),
    "source": "https://example.invalid/bash",
    "sources": ["[1] https://example.invalid/bash"],
    "hits": [{"title": "Bash", "url": "https://example.invalid/bash",
              "snippet": "Bash is a shell."}],
}

web_calls = []


def stub_web(q, resort=False):
    web_calls.append(q)
    out = dict(WEB_ANSWER)
    out["query"] = q
    return out


def controller(name, auto_web=False):
    c = tool_ctl.ToolCtl(user=name, data=os.path.join(TMP, name))
    c._web_lookup = stub_web
    c._auto_web = auto_web
    return c


def say(c, text, files=None):
    return c.handle(text, files=files)


# ---------- A/B. follow-ups after docs, web and record answers ----------
ctl = controller("follow")
say(ctl, "search the web for bash")
base = say(ctl, "search the web for bash")
for phrase, want in (("more detail", "depth"), ("more in depth", "depth"),
                     ("simpler", "simplify"), ("eli5", "simplify"),
                     ("give me an example", "example"),
                     ("explain that again", "depth"),
                     ("go deeper", "depth")):
    r = say(ctl, phrase)
    gate("web follow-up %r is %s" % (phrase, want),
         r.get("elaboration") == want, json.dumps(r)[:160])
r = say(ctl, "simpler")
gate("a second follow-up stays on the first answer",
     r.get("elaboration") == "simplify"
     and "already as plain" in str(r.get("value")),
     json.dumps(r)[:160])
for phrase in ("source?", "cite it", "which file", "where from",
               "where did you get that"):
    r = say(ctl, phrase)
    gate("provenance %r names the web source" % phrase,
         r.get("provenance") == "provenance"
         and "example.invalid/bash" in str(r.get("value")), json.dumps(r)[:160])
gate("no follow-up searched the web again", len(web_calls) == 2,
     "web calls: %d" % len(web_calls))

rec = controller("records")
say(rec, "i spent 25 dollars on lunch")
say(rec, "how much did i spend")
r = say(rec, "source?")
gate("provenance after a record answer names its archive",
     r.get("provenance") == "provenance"
     and "expenses.json" in str(r.get("value")), json.dumps(r)[:160])

empty = controller("empty")
r = say(empty, "source?")
gate("provenance with nothing answered is an honest line",
     r.get("status") == "smalltalk"
     and "no source" in (r.get("reply") or "").lower(), json.dumps(r)[:160])
r = say(empty, "more detail")
gate("elaboration with nothing answered is an honest line",
     r.get("status") == "smalltalk"
     and "nothing to elaborate" in (r.get("reply") or "").lower(),
     json.dumps(r)[:160])
r = say(empty, "read the docs in %s/definitely-missing" % TMP)
gate("a missing docs path is refused by name",
     r.get("status") == "abstain" and "path not found" in str(r.get("detail")),
     json.dumps(r)[:160])
r = say(empty, "source?")
gate("a stale citation never survives an intervening refusal",
     r.get("status") == "smalltalk"
     and "refusal" in (r.get("reply") or "").lower(), json.dumps(r)[:160])

# ---------- C. web offers -------------------------------------------------
off = controller("offers", auto_web=False)
web_calls.clear()
r = say(off, "what is bash?")
gate("auto-web off offers instead of searching",
     "search online" in (r.get("advice") or "") and web_calls == [],
     json.dumps(r)[:160])
r = say(off, "yes")
gate("yes accepts the offer and searches",
     r.get("tool") == "web" and web_calls == ["what is bash?"],
     json.dumps(r)[:160])
say(off, "what is zsh?")
r = say(off, "no")
gate("no declines the offer",
     r.get("status") == "smalltalk" and len(web_calls) == 1,
     json.dumps(r)[:160])
r = say(off, "yes")
gate("a declined offer cannot fire on a later yes",
     r.get("reason") == "nothing_pending" and len(web_calls) == 1,
     json.dumps(r)[:160])
say(off, "what is fish?")
r = say(off, "maybe")
gate("maybe keeps the offer open without searching",
     r.get("status") == "smalltalk" and len(web_calls) == 1,
     json.dumps(r)[:160])
r = say(off, "yes")
gate("yes after maybe searches the offered question",
     web_calls[-1] == "what is fish?", web_calls)
say(off, "what is tcsh?")
say(off, "how many expenses do i have")
r = say(off, "yes")
gate("a superseded offer expires",
     r.get("reason") == "nothing_pending" and "what is tcsh?" not in web_calls,
     web_calls)
say(off, "search the web for korn shell")
gate("an explicit search needs no consent", web_calls[-1] == "korn shell",
     web_calls)
on = controller("auto", auto_web=True)
web_calls.clear()
say(on, "what is dash?")
gate("auto-web on searches directly", web_calls == ["what is dash?"],
     web_calls)
say(on, "what is my average expense")
gate("a personal question never leaves for the web",
     "what is my average expense" not in web_calls, web_calls)

# ---------- D. documents --------------------------------------------------
if DOCS:
    docs = controller("documents")
    folder = os.path.join(TMP, "corpus")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "a file with spaces.md"), "w",
              encoding="utf-8") as fh:
        fh.write("# Spaced File\n\nThe spaced heading says hello.\n")
    with open(os.path.join(folder, "caf\u00e9 \u00fcn\u00efcode.md"), "w",
              encoding="utf-8") as fh:
        fh.write("# Unicode Cafe\n\nThe unicode heading serves coffee.\n")
    r = say(docs, "read the docs in %s" % folder)
    gate("a folder with spaced and unicode names ingests",
         r.get("status") == "done" and r.get("files") == 2,
         json.dumps(r)[:160])
    r = say(docs, "read the docs in %s/a file with spaces.md" % folder)
    gate("a spaced filename reads back",
         r.get("status") == "done" and r.get("files") == 1,
         json.dumps(r)[:160])
    r = say(docs, "read the docs in %s/caf\u00e9 \u00fcn\u00efcode.md"
            % folder)
    gate("a unicode filename reads back",
         r.get("status") == "done" and r.get("files") == 1,
         json.dumps(r)[:160])
    r = say(docs, "read the docs in %s/../../etc/passwd" % folder)
    gate("a traversal to a missing path is refused",
         r.get("status") == "abstain" and "path not found" in str(
             r.get("detail")), json.dumps(r)[:160])

stage = os.path.join(TMP, "stage")
os.makedirs(stage, exist_ok=True)


def staged(name, data):
    path = os.path.join(stage, name)
    with open(path, "wb" if isinstance(data, bytes) else "w") as fh:
        fh.write(data)
    return path


up = controller("uploads")
r = say(up, "read that file",
        files=[("photo.bin", staged("photo.bin", bytes(range(256)) * 20))])
gate("a binary upload is refused by name",
     r.get("status") == "abstain" and "binary" in str(r.get("detail")),
     json.dumps(r)[:160])
r = say(up, "read that file",
        files=[("broken.xml", staged("broken.xml", "<root><item>"))])
gate("a malformed XML upload is refused by name",
     r.get("status") == "abstain" and "well-formed" in str(r.get("detail")),
     json.dumps(r)[:160])
r = say(up, "read that file",
        files=[("gone.txt", os.path.join(stage, "gone.txt"))])
gate("a missing staged upload is refused by name",
     r.get("status") == "abstain" and "gone.txt" in str(r.get("detail")),
     json.dumps(r)[:160])
r = say(up, "read that file",
        files=[("r\u00e9sum\u00e9 caf\u00e9.txt",
                staged("r\u00e9sum\u00e9 caf\u00e9.txt", "engineer\n"))])
gate("a unicode upload filename reads back",
     r.get("status") == "done" and r.get("source") == "r\u00e9sum\u00e9 caf\u00e9.txt",
     json.dumps(r)[:160])
huge = os.path.join(TMP, "huge.md")
with open(huge, "w", encoding="utf-8") as fh:
    fh.write("# Turbine\n\n" + ("The turbine spins fast. " * 40000))
r = say(up, "read the docs in %s" % huge)
gate("a ~1MB text file ingests", r.get("status") == "done",
     json.dumps(r)[:140])
r = say(up, "what does the turbine say about spinning?")
gate("and is answerable", r.get("status") == "done"
     and "turbine" in str(r.get("value")).lower(), json.dumps(r)[:160])

# ---------- E. business answers ------------------------------------------
biz = controller("business")
orders = staged("orders.xml", (
    "<?xml version='1.0'?><orders>"
    "<order><id>1</id><product>A</product><quantity>2</quantity>"
    "<unit_price>3.5</unit_price><currency>USD</currency></order>"
    "<order><id>2</id><product>A</product><quantity>1</quantity>"
    "<unit_price>3.5</unit_price><currency>USD</currency></order>"
    "</orders>"))
say(biz, "read that file", files=[("orders.xml", orders)])
r = say(biz, "total sales by product")
gate("a business table cites nothing by default",
     r.get("status") == "done" and not r.get("source")
     and "Source:" not in str(r.get("value")), json.dumps(r)[:160])
r = say(biz, "source?")
gate("a citation request after the table names the file",
     r.get("provenance") == "provenance"
     and "orders.xml" in str(r.get("value")), json.dumps(r)[:160])
r = say(biz, "total sales by product, which file?")
gate("an in-sentence citation request rides on the table",
     r.get("status") == "done" and "Source: orders.xml"
     in str(r.get("value")), json.dumps(r)[:160])

shutil.rmtree(TMP, ignore_errors=True)
print("EDGE-CASES-%s" % ("OK" if not FAIL else "FAILED"))
sys.exit(1 if FAIL else 0)
