#!/usr/bin/env python3
"""Received-file flow: harness uploads -> searchable inbox -> kind saves.

DSH stages an uploaded file on local disk (a verbatim read-only copy)
and rides its address as handle text. The model files the copy into its
documents tree, the archive model covers it (search integration), and
"save this file with the Xs" moves it where its siblings live.

Evidence classes:
  1. receive   - files kwarg lands in documents/inbox; the tree joins
                 the manifest; a bare upload answers with the ack and
                 the save hint; a real command still wins over the ack.
  2. save      - "save this with the reports" moves the received file
                 to documents/reports/; a follow-up save without files
                 moves the newest inbox file; "with the others" infers
                 the kind from the file's own name.
  3. search    - the filed file's content is answerable from the
                 documents archive.
  4. honesty   - a save with nothing received abstains no_subject; the
                 rebar_api handle parse strips the boilerplate.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="rebar_docs_save_")
TMP_DATA = os.path.join(ROOT, "data")
STAGE = os.path.join(ROOT, "stage")

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-34s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(STAGE)


def stage(name, body):
    p = os.path.join(STAGE, name)
    open(p, "w").write(body)
    return p


p_report = stage("Q3-report.txt",
                 "quarterly report\nthe mascot of the project is a falcon\n")
p_note = stage("meeting-note.txt", "standup note: buy a new kettle\n")
p_invoice = stage("acme-invoice.txt", "invoice total: 250 dollars\n")

ctl = tool_ctl.ToolCtl(user="alice", data=TMP_DATA)


def inbox():
    d = os.path.join(ctl.data, "documents", "inbox")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def docs_tree():
    d = os.path.join(ctl.data, "documents")
    out = {}
    for root, _dirs, files in os.walk(d):
        for f in files:
            out[os.path.relpath(os.path.join(root, f), d)] = 1
    return sorted(out)


# --- 1. receive ---
r = ctl.handle("", files=[("Q3-report.txt", p_report)])
gate("bare upload acks done",
     r.get("status") == "done" and r.get("tool") == "docs"
     and r.get("action") == "receive", json.dumps(r)[:140])
gate("file filed to inbox", inbox() == ["Q3-report.txt"], str(inbox()))
gate("ack carries the save hint", "save this" in r.get("note", ""),
     r.get("note", "")[:80])
man = json.load(open(os.path.join(ctl.data, "docs_manifest.json")))
_mpaths = [e[0] if isinstance(e, (list, tuple)) else e
           for e in man.get("paths", [])]
gate("documents tree joins the manifest",
     os.path.join(ctl.data, "documents") in _mpaths,
     str(man.get("paths")))

r = ctl.handle("add milk to my shopping list",
               files=[("meeting-note.txt", p_note)])
gate("real command wins over the ack",
     r.get("status") == "done" and r.get("tool") == "shopping",
     json.dumps(r)[:120])
gate("second file still filed", "meeting-note.txt" in inbox(), str(inbox()))

# --- 2. save ---
r = ctl.handle("save this file with the reports")
gate("follow-up save moves newest",
     r.get("status") == "done" and r.get("action") == "save"
     and r.get("folder") == "reports",
     json.dumps(r)[:140])
gate("note saved with the reports",
     docs_tree() == ["inbox/Q3-report.txt",
                     "reports/meeting-note.txt"], str(docs_tree()))

r = ctl.handle("save that Q3 file with the quarterly reports",
               files=[("Q3-report.txt", p_report)])
gate("same-message save to named folder",
     r.get("status") == "done" and r.get("folder") == "quarterly reports",
     json.dumps(r)[:140])
gate("both copies live in the tree",
     len([f for f in docs_tree() if "Q3" in f]) == 2, str(docs_tree()))

r = ctl.handle("save this with the others",
               files=[("acme-invoice.txt", p_invoice)])
gate("with the others infers invoices",
     r.get("status") == "done" and r.get("folder") == "invoices",
     json.dumps(r)[:140])
gate("invoice filed by inference",
     any(f.startswith("invoices/acme") for f in docs_tree()),
     str(docs_tree()))

# drain the inbox: a save with NOTHING received must abstain
shutil.rmtree(os.path.join(ctl.data, "documents", "inbox"))
r = ctl.handle("save this with the reports")
gate("save with nothing received abstains",
     r.get("status") == "abstain" and r.get("reason") == "no_subject",
     json.dumps(r)[:140])

# --- 3. search integration ---
r = ctl.handle("what is the mascot of the project")
gate("filed file is searchable",
     "falcon" in json.dumps(r.get("value", "")), json.dumps(r)[:200])
r = ctl.handle("how much did the acme invoice cost")
gate("invoice content answerable", "250" in json.dumps(r.get("value", "")),
     json.dumps(r)[:200])

# --- 4. rebar_api handle parse ---
import rebar_api  # noqa: E402

HANDLE = ('[File "Q3-report.txt" (42 bytes, sha256:deadbeef): verbatim '
          'read-only copy saved at "%s". Read that path with your file '
          'tools when its contents are needed; copy it to a writable '
          'location before modifying it.]' % p_report)
found = rebar_api.FILE_HANDLE_RE.findall(HANDLE)
gate("handle parsed",
     found and found[0][0] == "Q3-report.txt" and found[0][2] == p_report,
     str(found)[:120])
clean = rebar_api.FILE_HANDLE_RE.sub("", HANDLE + "\nsave this file").strip()
gate("handle stripped from the command", clean == "save this file",
     repr(clean))

print("\n%s: %d" % ("DOCS-SAVE-DONE" if not FAIL else "DOCS-SAVE-FAIL",
                   FAIL))
sys.exit(1 if FAIL else 0)
