#!/usr/bin/env python3
"""Zero hallucination, measured: an answer has to carry its own evidence.

The claim the product rests on is that a personal answer is retrieved, not
generated. That claim is only worth anything if it is checked, so this suite
drives the store and measures the invariants that make it true:

  H1 a stored answer names its archive, its record and its window
  H2 every citation points at a record the store actually holds
  H3 an unanswerable personal question abstains and cites nothing
  H4 a missing value is asked for, not invented (intent kept, data refused)
  H5 a corrected answer cites the current window, not the one it replaced
  H6 no answer with records lacks evidence, across a sample of turns
  H7 no citation names an archive the registry does not declare
  H8 an abstention never carries evidence, even when the store was read

An abstention is a success here, not a gap: the failure being measured is a
confident sentence with nothing behind it.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(REPO), "rebar-mcp"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = "/tmp/rebar_suites/hallucination_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)
SEED = json.load(open(tool_ctl.BUNDLED))
for seeded in SEED["tools"]:
    with open(os.path.join(DATA, seeded["archive"]), "w") as fh:
        json.dump([], fh)

ctl = tool_ctl.ToolCtl(data=ROOT)
REG = json.load(open(tool_ctl.BUNDLED))
TOOLS = {t["name"]: t for t in REG["tools"]}
ARCHIVES = {t["archive"] for t in REG["tools"]}
fail = 0


def verdict(name, ok, detail=""):
    global fail
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       "" if ok else " - " + str(detail)[:200]))
    if not ok:
        fail += 1


def stored_ids(tool):
    return {str(r.get("id")) for r in ctl._read(tool)}


ctl.handle("remember that my wifi is net5")

# ---- H1 a stored answer carries its evidence ------------------------------
run = ctl.handle("what is my wifi")
ev = run.get("evidence") or []
rec = (run.get("records") or [{}])[0]
verdict("H1 a stored answer names archive, record and window",
        bool(ev) and ev[0].get("archive") == "facts.json"
        and str(ev[0].get("id")) == str(rec.get("id"))
        and bool(ev[0].get("since"))
        and ev[0].get("verified") == "stored", run.get("evidence"))

# ---- H2 a citation points at a record the store holds --------------------
live = stored_ids("facts")
verdict("H2 every citation resolves to a stored record",
        bool(ev) and all(str(c.get("id")) in live for c in ev), ev)

# ---- H3 an unanswerable personal question cites nothing ------------------
miss = ctl.handle("what is my locker code")
verdict("H3 an unanswerable personal question abstains and cites nothing",
        miss.get("status") == "abstain" and not miss.get("evidence"),
        miss)

# ---- H4 a missing value is asked for, not invented -----------------------
asked = []
for phrase in ("log a coffee", "add a meeting"):
    got = ctl.handle(phrase)
    if got.get("status") == "abstain" and got.get("reason") == "no_value":
        asked.append((phrase, got))
verdict("H4 a missing value is asked for rather than invented",
        bool(asked) and all("state it explicitly" in str(g.get("note"))
                            for _p, g in asked),
        [(p, g.get("note")) for p, g in asked])
verdict("H4b the refusal cites nothing",
        all(not g.get("evidence") for _p, g in asked), asked)

# ---- H5 a corrected answer cites the current window ----------------------
before = ctl._read("facts")[0]
ctl.do_edit("facts", before, {"value": "net6"})
after = ctl._read("facts")[0]
evd = (ctl.handle("what is my wifi")).get("evidence") or []
verdict("H5 a corrected answer cites the window it is true for",
        bool(evd) and evd[0].get("since") == after.get("valid_from")
        and evd[0].get("since") != before.get("valid_from"), evd)

# ---- H6 no answer with records lacks evidence ----------------------------
naked = []
for phrase in ("what is my wifi", "what is the wifi", "tell me my wifi",
               "what is my plate", "what is my motto",
               "what is the procedure for sharpening the knives"):
    got = ctl.handle(phrase)
    if got.get("status") == "done" and got.get("records") and not got.get("evidence"):
        naked.append((phrase, got.get("tool")))
verdict("H6 no answer with records lacks evidence", not naked, naked)

# ---- H7 no citation names an undeclared archive --------------------------
bad = [c for c in ev if c.get("archive") not in ARCHIVES]
verdict("H7 no citation names an archive the registry does not declare",
        not bad, bad)

# ---- H8 an abstention never carries evidence ----------------------------
clean = True
for phrase in ("what is my locker code", "who won the world cup in 1998 §"):
    got = ctl.handle(phrase)
    if got.get("status") == "abstain" and got.get("evidence"):
        clean = False
verdict("H8 an abstention never carries evidence", clean)

# ---- H9 a record with no known window says so, and invents none ---------
plain = {"id": "f9", "title": "spare key", "value": "under the mat",
         "source": "user:default"}
path = os.path.join(DATA, "facts.json")
rows = json.load(open(path))
rows.append(plain)
with open(path, "w") as fh:
    json.dump(rows, fh)
got = (ctl.handle("what is my spare key")).get("evidence") or []
since = [c.get("since") for c in got if str(c.get("id")) == "f9"]
verdict("H9 an unknown window is reported as unknown", since == ["unknown"],
        got)

import subprocess

# ---- H10..H14 the answer has to survive a second, independent pass -------
HERE = os.path.dirname(os.path.abspath(__file__))
# "locker code" is a credential and the engine refuses to store one by design,
# so teaching it here tested the refusal while the gates below waited for an
# answer: every clean-answer check was passing on an abstention. A title that is
# not a secret is what these gates are about, and the refusal keeps its own gate
# in H8.
ctl.handle("remember that my desk drawer is delta four")
res = ctl.handle("what is my desk drawer")
verdict("H10 a clean answer passes its own check",
        res.get("status") == "done" and bool(res.get("evidence")), res)

rows = json.load(open(os.path.join(DATA, "facts.json")))
for row in rows:
    if row.get("title") == "desk drawer":
        row["value"] = "echo five"
with open(os.path.join(DATA, "facts.json"), "w") as fh:
    json.dump(rows, fh)

replay = dict(res)
replay.pop("evidence", None)
stale = ctl._verify(replay)
verdict("H11 the answer is refused when the record moved under it",
        stale.get("status") == "abstain"
        and stale.get("reason") == "verify_failed", stale)
verdict("H11b a refusal hands back no values and no citation",
        not stale.get("records") and not stale.get("evidence"), stale)

ctl.handle("remember that my spare tyre is in the shed")
res2 = ctl.handle("what is my spare tyre")
rows = [r for r in json.load(open(os.path.join(DATA, "facts.json")))
        if r.get("title") != "spare tyre"]
with open(os.path.join(DATA, "facts.json"), "w") as fh:
    json.dump(rows, fh)
replay = dict(res2)
replay.pop("evidence", None)
gone = ctl._verify(replay)
verdict("H12 the answer is refused when the record is gone",
        gone.get("status") == "abstain"
        and gone.get("reason") == "verify_failed", gone)

answer_path = os.path.join(ROOT, "answer.json")
fresh = ctl.handle("what is my desk drawer")
with open(answer_path, "w") as fh:
    json.dump(fresh, fh, indent=1)
checker = [sys.executable, os.path.join(HERE, "verify_answer.py"),
           answer_path, "--data", DATA]
run = subprocess.run(checker, capture_output=True, text=True)
verdict("H13 an independent checker reproduces the answer",
        run.returncode == 0 and fresh.get("status") == "done"
        and bool(fresh.get("evidence")), run.stdout + run.stderr)

tampered = json.loads(json.dumps(fresh))
tampered["evidence"][0]["id"] = "f999"
with open(answer_path, "w") as fh:
    json.dump(tampered, fh)
run = subprocess.run(checker, capture_output=True, text=True)
verdict("H14 a citation that does not reproduce is caught",
        run.returncode == 1, run.stdout + run.stderr)
digests = [c.get("digest") for c in (fresh.get("evidence") or [])]
verdict("H14b every citation carries a digest anyone can recompute",
        bool(digests) and all(d and len(d) == 64 for d in digests), digests)

print("\nFAILS: %d" % fail)
shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(1 if fail else 0)
