"""The stage-2 knowledge-join gates.

The trained pair scorer bridges the recall gap the lexical join cannot
see: same subject, disjoint surface vocabulary. Its deployment shape is
tested here end to end through the docs layer:

  1. env off (REBAR_PAIRS unset)  -> disjoint facts stay silent (B1 only)
  2. env on  + disjoint fact     -> the scorer attaches it, cited
  3. env on  + shared-word trap  -> the scorer refuses, silence
  4. env on  + another user      -> isolation unchanged
  5. env on  + no checkpoint     -> fails safe to B1 behavior

Requires /data/ornith-byte/rebar8_pairs.pt (train_pair.py output) for
gates 2-3; runs on the venv python (torch + sklearn).
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ.pop("REBAR_PAIRS", None)
import rebartools.tool_ctl as tool_ctl  # noqa: E402

TMP = "/tmp/rebar_pair_join"
FOLDER = os.path.join(TMP, "docs")
GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-40s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)


shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(FOLDER)
open(os.path.join(FOLDER, "fitness.md"), "w").write(
    "### the fitness center\n\n"
    "The fitness center is open until 10pm on weekdays. Cardio equipment "
    "is on the second floor.\n")
open(os.path.join(FOLDER, "park.md"), "w").write(
    "### the office park\n\n"
    "The office park has a fountain and benches. Lunch crowds gather "
    "there at noon.\n")

CKPT = os.environ.get("REBAR_PAIRS_CKPT",
                      "/data/ornith-byte/rebar8_pairs.pt")
HAVE_CKPT = os.path.exists(CKPT)

# --- 1. env off: the lexical join only (B1 baseline) -------------------
alice = tool_ctl.ToolCtl(user="alice", data=TMP)
r = alice.handle("read the documents in %s" % FOLDER)
gate("ingest done", r.get("status") == "done", json.dumps(r)[:90])
r = alice.handle("remember that my gym is Fitness One")
gate("disjoint fact taught", r.get("status") == "done"
     and r.get("tool") == "facts", json.dumps(r)[:90])
r = alice.handle("what is the fitness center")
v = r.get("value", "")
note = r.get("note") or ""
gate("docs answer", r.get("status") == "done" and "10pm" in v,
     json.dumps(v)[:140])
gate("env off stays silent (lexical only)",
     "Related from your notes:" not in note, "")

if not HAVE_CKPT:
    gate("checkpoint present (skips stage-2 gates)", False,
         "run train_pair.py first")
else:
    # --- 2. env on: the scorer bridges the disjoint fact ---------------
    os.environ["REBAR_PAIRS"] = "1"
    r = alice.handle("what is the fitness center")
    v = r.get("value", "")
    note = r.get("note") or ""
    gate("stage-2 join attached", "gym = Fitness One" in note,
         json.dumps(note)[-160:])
    gate("stage-2 cited", "Related from your notes:" in note
         and "(facts" in note, "")
    gate("join stays out of the answer",
         "Related from your notes:" not in v and "10pm" in v, "")

    # --- 3. env on: the trap stays silent -------------------------------
    r = alice.handle("what is the office park")
    v = r.get("value", "")
    note = r.get("note") or ""
    gate("trap answer", r.get("status") == "done" and "fountain" in v,
         json.dumps(v)[:120])
    gate("trap stays silent (zero wrong joins)",
         "Related from your notes:" not in note, json.dumps(note)[-120:])

    # --- 4. isolation: bob's facts are his own --------------------------
    bob = tool_ctl.ToolCtl(user="bob", data=TMP)
    r = bob.handle("read the documents in %s" % FOLDER)
    r = bob.handle("what is the fitness center")
    v = r.get("value", "")
    note = r.get("note") or ""
    gate("bob never sees alice's facts",
         "Fitness One" not in v and "Related from your notes:" not in note,
         json.dumps(note or v)[-100:])

    # --- 5. fails safe when the checkpoint vanishes ---------------------
    os.environ["REBAR_PAIRS_CKPT"] = "/data/ornith-byte/does_not_exist.pt"
    import pair_scorer
    pair_scorer._M = None  # drop any cached model
    r = alice.handle("what is the fitness center")
    v = r.get("value", "")
    note = r.get("note") or ""
    gate("missing ckpt fails safe to B1",
         "Related from your notes:" not in note and r.get("status") == "done",
         "")

ok = sum(1 for _, c in GATES if c)
print("PAIR-JOIN-TEST-DONE %d/%d gates pass" % (ok, len(GATES)),
      flush=True)
sys.exit(0 if ok == len(GATES) else 1)
