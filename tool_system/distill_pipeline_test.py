"""The distillation pipeline's glue: export filter, score shape, and the gate.

Doctrine under test:
- a row is exported only when the accepted repair carries the replay outcome
  that can check it; accepted-without-outcome is skipped, refusals never
  become targets
- `score` writes the recall/precision pair in the shape `decide()` reads
- a candidate that ties on the battery and loses on the moments is refused
- a candidate that wins both is promoted, as a pointer write in the data root

No network, no real checkpoint, no real battery: rows are fake journal rows
and the scorer is replaced by a fake one in this file.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = tempfile.mkdtemp(prefix="rebar_distill_pipeline_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ.pop("REBAR_CAPTURE", None)
os.environ.pop("REBAR_DECODER", None)
os.environ.pop("REBAR_INTENT_CKPT", None)

import distill  # noqa: E402
import distill_pipeline as DP  # noqa: E402

fails = 0


def check(msg, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + msg
          + ("" if ok else "  | " + str(detail)))
    return 0 if ok else 1


def run(fn, *argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*argv)
    return rc, buf.getvalue()


def journal(rows):
    p = os.path.join(ROOT, "journal.jsonl")
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return p


JP = journal([
    # accepted, with the replay outcome -> the one usable row
    {"ts": 1.0, "text": "add bred", "proposal": "add bread",
     "verdict": "accepted",
     "replay": {"status": "done", "tool": "shopping"}},
    # accepted twice: distill.rows dedupes it
    {"ts": 2.0, "text": "add bred", "proposal": "add bread",
     "verdict": "accepted",
     "replay": {"status": "done", "tool": "shopping"}},
    # accepted but no replay outcome: nothing to check it against
    {"ts": 3.0, "text": "add mlik", "proposal": "add milk",
     "verdict": "accepted"},
    # a refusal is evidence, never a target
    {"ts": 4.0, "text": "add olive coil", "proposal": "add oil",
     "verdict": "copy_rejected", "replay": {"status": "abstain"}},
])

OUT = os.path.join(ROOT, "rows.jsonl")
rc, _ = run(DP.cmd_export, JP, OUT)
got = [json.loads(line) for line in open(OUT) if line.strip()]

fails += check(
    "P1 accepted rows without a check are skipped, deduped, refusals dropped",
    rc == 0 and len(got) == 1 and got[0]["prompt"] == "add bred"
    and got[0]["target"] == "add bread"
    and got[0]["check"] == {"status": "done", "tool": "shopping"},
    got)

# P2: the scorer is fake here; what is under test is the report it writes,
# which must be readable by distill.decide (hits + <key>_total).
DP.battery_score = lambda ckpt: {
    "ckpt": ckpt,
    "recall": 169, "recall_total": 170,
    "precision": 18, "precision_total": 18}
REP = os.path.join(ROOT, "battery.json")
rc, _ = run(DP.cmd_score, "fake.pt", REP)
scored = json.load(open(REP))
fails += check(
    "P2 score writes the recall/precision pair decide() reads",
    rc == 0 and scored["recall"] == 169 and scored["recall_total"] == 170
    and scored["precision"] == 18 and scored["precision_total"] == 18
    and distill._rate(scored, "recall") == 169 / 170.0,
    scored)

INC = os.path.join(ROOT, "incumbent.json")
CAND = os.path.join(ROOT, "candidate.json")
MOM = os.path.join(ROOT, "moments.json")
base = {"recall": 169, "recall_total": 170,
        "precision": 18, "precision_total": 18}
json.dump(base, open(INC, "w"))
json.dump(dict(base), open(CAND, "w"))  # a tie on the battery

# P3: tie on the battery, lose at the moments -> refused, pointer untouched
json.dump({"measured": 6, "wins": 2, "losses": 4}, open(MOM, "w"))
CK = os.path.join(ROOT, "candidate.pt")
open(CK, "wb").write(b"not a real checkpoint, only a path")
rc, txt = run(DP.cmd_decide, INC, CAND, MOM, CK)
r3 = json.loads(txt)
fails += check(
    "P3 a battery tie that loses on moments is refused and not promoted",
    rc == 1 and r3["promote"] is False
    and any("moments" in w for w in r3["why"])
    and not os.path.exists(os.path.join(ROOT, "intent_ckpt.json")),
    [rc, r3])

# P4: wins both -> promoted in this (temp) data root
json.dump({"measured": 6, "wins": 5, "losses": 1}, open(MOM, "w"))
rc, txt = run(DP.cmd_decide, INC, CAND, MOM, CK)
r4 = json.loads(txt)
ptr = json.load(open(os.path.join(ROOT, "intent_ckpt.json")))
fails += check(
    "P4 a candidate that wins both is promoted in the temp data root",
    rc == 0 and r4["promote"] is True and r4["promoted"]["ok"] is True
    and ptr["ckpt"] == CK,
    [rc, r4, ptr])

print("")
print("distill_pipeline: %d FAIL" % fails if fails
      else "distill_pipeline: all pass")
sys.exit(1 if fails else 0)
