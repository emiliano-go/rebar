"""Diagram follow-up over the docs layer ("full session" context).

Evidence classes:
  1. topic memory  - "what is r097" then "make a diagram explaining it"
                     diagrams r097 (the anaphor resolves to the last topic).
  2. explicit      - "make a diagram of the retry queue" works without a
                     prior question.
  3. honesty       - no topic yet, unattested subject, and a one-sentence
                     extract each abstain with a reason; a sentence that
                     merely mentions a diagram is NOT hijacked.
  4. session scope - a fresh ToolCtl (new session) has no topic until it
                     answers a question; then the anaphor works again.
  5. rendering     - rebar_api.render fences the mermaid and names the source.
Run with the venv python (numpy+sklearn). Exit 0 iff all gates green.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
TMP = "/tmp/rebar_diag_test"
TMP_DATA = TMP + "/data"
os.environ["REBAR_DATA_ROOT"] = TMP_DATA

import rebartools.tool_ctl as tool_ctl
import rebar_api

FOLDER = TMP + "/folder"
FILES = {
    "r097.md": (
        "# R097\n\nR097 is the retry queue. It buffers failed jobs for up to "
        "five attempts. Each attempt waits two seconds before trying again. "
        "Jobs that fail five times go to the dead letter shelf.\n"),
    "thin.md": "The front desk phone is 2400. That is all we know.\n",
}

gates = []


def gate(name, ok, detail=""):
    gates.append((name, bool(ok)))
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       (" | " + str(detail)[:160]) if detail and not ok else ""))


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(FOLDER)
    for fn, body in FILES.items():
        with open(os.path.join(FOLDER, fn), "w") as fh:
            fh.write(body)

    a = tool_ctl.ToolCtl(user="alice", data=TMP_DATA)

    # --- ingest + topic memory ---
    r = a.handle("read the documents in %s" % FOLDER)
    gate("ingest", r.get("status") == "done" and r.get("action") == "ingest", r)

    r = a.handle("what is r097")
    gate("whatis-r097", r.get("status") == "done" and r.get("tool") == "docs", r)

    r = a.handle("make a diagram explaining it")
    v = r.get("value") or ""
    gate("diagram-anaphor",
         r.get("status") == "done" and r.get("action") == "diagram"
         and r.get("subject") == "r097"
         and v.startswith("flowchart TD") and "N1[" in v and "N4[" in v
         and r.get("source") == "r097.md",
         r)

    # --- explicit subject, no prior question needed ---
    b = tool_ctl.ToolCtl(user="alice", data=TMP_DATA)
    r = b.handle("make a diagram of the retry queue")
    gate("diagram-explicit",
         r.get("status") == "done" and r.get("action") == "diagram"
         and r.get("subject") == "the retry queue", r)

    # --- honesty: thin extract ---
    r = a.handle("make a diagram of the front desk phone")
    gate("thin-abstain",
         r.get("status") == "abstain" and "single point" in (r.get("detail") or ""), r)

    # --- honesty: unattested subject ---
    r = a.handle("make a diagram of the flux capacitor")
    gate("unattested-abstain",
         r.get("status") == "abstain"
         and "no grounded extract" in (r.get("detail") or ""), r)

    # --- honesty: a QUESTION about a diagram is not a diagram command ---
    r = a.handle("what does the diagram in the manual show")
    gate("question-not-hijacked", r.get("action") != "diagram", r)

    # --- session scope: fresh instance, anaphor first -> honest abstain ---
    c = tool_ctl.ToolCtl(user="alice", data=TMP_DATA)
    r = c.handle("make a diagram explaining it")
    gate("fresh-no-topic",
         r.get("status") == "abstain"
         and "nothing to diagram" in (r.get("detail") or ""), r)
    r = c.handle("what is r097")
    r = c.handle("draw a flowchart explaining it")
    gate("fresh-after-question",
         r.get("status") == "done" and r.get("action") == "diagram"
         and r.get("subject") == "r097", r)

    # --- rendering ---
    d = c.handle("what is r097")
    r = c.handle("make a diagram explaining it")
    txt = rebar_api.render(r)
    gate("render-mermaid",
         txt.startswith("```mermaid") and "```" in txt[10:]
         and "r097.md" in txt and "nothing invented" in txt, txt[:160])

    # --- no archive at all: the command falls through, never invents ---
    z = tool_ctl.ToolCtl(user="zoe", data=TMP_DATA)
    r = z.handle("make a diagram explaining it")
    gate("no-archive-fallthrough",
         r.get("status") == "abstain" and r.get("reason") == "no_tool", r)

    n = sum(1 for _, ok in gates if ok)
    print("DIAGRAM-TEST %d/%d" % (n, len(gates)))
    return 0 if n == len(gates) else 1


sys.exit(main())
