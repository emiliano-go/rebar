"""Phase D: the journal as training data, and the gate that guards a promotion.

Doctrine under test:
- only accepted repairs become training pairs; a refusal is not a target
- the gate has two independent vetoes, the moments and the battery, and a veto
  means the incumbent keeps serving
- a promotion is a pointer write, so a rollback never depends on a backup file
  having survived
- the runtime resolves env, then pointer, then default, and a pointer at a file
  that no longer exists falls through instead of failing to load
"""
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = tempfile.mkdtemp(prefix="rebar_distill_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ.pop("REBAR_CAPTURE", None)
os.environ.pop("REBAR_INTENT_CKPT", None)

import distill
import intent_decoder


def check(msg, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + msg + ("" if ok else "  | " + str(detail)))
    return 0 if ok else 1


fails = 0


def journal(rows):
    p = os.path.join(ROOT, "journal.jsonl")
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return p


def ckpt(name):
    p = os.path.join(ROOT, name)
    with open(p, "wb") as fh:
        fh.write(b"not a real checkpoint, only a path")
    return p


# D1: only accepted repairs become pairs, deduped, capped by limit
jp = journal([
    {"ts": 1.0, "text": "add bred", "proposal": "add bread", "verdict": "accepted"},
    {"ts": 2.0, "text": "add bred", "proposal": "add bread", "verdict": "accepted"},
    {"ts": 3.0, "text": "add milk", "proposal": "add milk", "verdict": "accepted"},
    {"ts": 4.0, "text": "add oliv coil", "proposal": "add oil",
     "verdict": "copy_rejected"},
    {"ts": 5.0, "text": "add tea", "verdict": "accepted"},
])
got = distill.rows(journal=jp)
one = distill.rows(journal=jp, limit=1)
fails += check("D1 only accepted repairs, deduped, and capped",
               len(got) == 2 and len(one) == 1
               and [r["target"] for r in got] == ["add bread", "add milk"],
               [r.get("target") for r in got])

# D2: a precision drop vetoes, whatever the moments say
mom_good = {"measured": 6, "wins": 5, "losses": 1}
batt = {"recall": 159, "recall_n": 170, "precision": 18, "precision_n": 18}
bad_p = dict(batt, precision=17)
r2 = distill.decide(mom_good, batt, bad_p)
fails += check("D2 a precision drop keeps the incumbent",
               r2["promote"] is False
               and any("precision" in w and "drops" in w for w in r2["why"]),
               r2["why"])

# D3: a recall drop vetoes too, and so does losing at the moments
bad_r = dict(batt, recall=157)
r3 = distill.decide(mom_good, batt, bad_r)
r3b = distill.decide({"measured": 6, "wins": 2, "losses": 4}, batt, batt)
fails += check("D3 a recall drop or a moment loss keeps the incumbent",
               r3["promote"] is False and r3b["promote"] is False
               and any("recall" in w for w in r3["why"])
               and any("moments" in w for w in r3b["why"]),
               [r3["why"], r3b["why"]])

# D4: promote only on positive evidence from both gates, and never on three rows
r4 = distill.decide(mom_good, batt, batt)
r4b = distill.decide({"measured": 4, "wins": 4, "losses": 0}, batt, batt)
fails += check("D4 promotion needs both gates and enough moments",
               r4["promote"] is True and r4b["promote"] is False
               and any("only 4 measurable" in w for w in r4b["why"]),
               [r4["promote"], r4b["why"]])

# D4b: a bare ratio has no denominator, and bools are not counts.
bare = {"recall": 1.0, "precision": 1.0}
bools = {"recall": True, "recall_n": True,
         "precision": True, "precision_n": True}
r4c = distill.decide(mom_good, bare, bare)
r4d = distill.decide(mom_good, bools, bools)
fails += check("D4b a bare ratio or bool counts cannot promote",
               r4c["promote"] is False and r4d["promote"] is False
               and any("recall" in w for w in r4c["why"])
               and any("precision" in w for w in r4d["why"]),
               [r4c["why"], r4d["why"]])

# D5: promotion is a pointer, and rollback needs nothing but the pointer
a, b = ckpt("a.pt"), ckpt("b.pt")
p1 = distill.promote(a)
p2 = distill.promote(b)
rb1 = distill.rollback()
rb2 = distill.rollback()
gone = distill.promote(os.path.join(ROOT, "nope.pt"))
fails += check("D5 promote and rollback write only the pointer",
               p1["ok"] and p2["previous"] == a and rb1["ckpt"] == a
               and rb1["previous"] == b and rb2["ckpt"] == b
               and gone["ok"] is False,
               [p1, p2, rb1, rb2, gone])

# D6: the runtime resolves env, then pointer, then default
pointer = {"ckpt": a}
with open(os.path.join(ROOT, "intent_ckpt.json"), "w") as fh:
    json.dump(pointer, fh)
via_pointer = intent_decoder._ckpt()
os.environ["REBAR_INTENT_CKPT"] = b
via_env = intent_decoder._ckpt()
os.environ.pop("REBAR_INTENT_CKPT", None)
with open(os.path.join(ROOT, "intent_ckpt.json"), "w") as fh:
    json.dump({"ckpt": os.path.join(ROOT, "vanished.pt")}, fh)
via_default = intent_decoder._ckpt()
# The default is the shipped arm when it is present (distill.DEFAULT_CKPT),
# falling back to the legacy research path only where it is not. Asserting the
# legacy literal made this gate fail on every install that has the arm, which
# is the install the runtime actually serves.
fails += check("D6 env then pointer then default, and a stale pointer falls through",
               via_pointer == a and via_env == b
               and via_default == distill.DEFAULT_CKPT,
               [via_pointer, via_env, via_default])


def set_pointer(d):
    with open(os.path.join(ROOT, "intent_ckpt.json"), "w") as fh:
        json.dump(d, fh)


def run_cli(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = distill.main(list(argv))
    return rc, buf.getvalue()


# D7-D11: the promote command takes exactly one path, in either form, and
# refuses everything else without touching the pointer it would replace.
seeded = {"ckpt": a, "previous": b, "since": "seed"}
set_pointer({"ckpt": "", "previous": "", "since": "seed"})
rc7, out7 = run_cli("promote", a)
fails += check("D7 a positional path is promoted",
               rc7 == 0 and distill.pointer().get("ckpt") == a, [rc7, out7])

rc8, out8 = run_cli("promote", "--path", b)
fails += check("D8 --path is promoted too",
               rc8 == 0 and distill.pointer().get("ckpt") == b, [rc8, out8])

set_pointer(seeded)
rc9, out9 = run_cli("promote")
fails += check("D9 no path refuses and leaves the pointer alone",
               rc9 != 0 and distill.pointer() == seeded, [rc9, out9])

set_pointer(seeded)
rc10, out10 = run_cli("promote", ROOT)
fails += check("D10 a directory is refused",
               rc10 != 0 and distill.pointer() == seeded, [rc10, out10])

set_pointer(seeded)
rc11, out11 = run_cli("promote", "--path", os.path.join(ROOT, "missing.pt"))
fails += check("D11 a missing path is refused and the pointer survives",
               rc11 != 0 and distill.pointer() == seeded, [rc11, out11])

# D12: promoting the arm that already serves is a no-op, not a rewrite of
# the rollback target. The old write set previous = ckpt, so a second promote
# of the same arm made rollback land on the same arm and report success.
set_pointer({"ckpt": a, "previous": b, "since": "seed"})
again = distill.promote(a)
after = distill.pointer()
rb_after = distill.rollback()
fails += check("D12 re-promoting the serving arm keeps the rollback target",
               again["ok"] and again.get("unchanged") is True
               and after == {"ckpt": a, "previous": b, "since": "seed"}
               and rb_after["ok"] and rb_after["ckpt"] == b,
               [again, after, rb_after])

# D13: the first promotion records what was serving before the pointer
# existed, so a promoted arm always has somewhere to roll back to.
set_pointer({"ckpt": "", "previous": "", "since": ""})
os.environ.pop("REBAR_INTENT_CKPT", None)
was_serving = distill.serve()["ckpt"]
first = distill.promote(a)
rb_first = distill.rollback()
fails += check("D13 the first promotion records the serving checkpoint",
               first["ok"] and first["previous"] == was_serving
               and rb_first["ok"] and rb_first["ckpt"] == was_serving,
               [first, was_serving, rb_first])

# D14: a pointer whose halves are equal cannot roll back, and says so
# instead of reporting a move that never happened.
set_pointer({"ckpt": a, "previous": a, "since": "seed"})
rb_same = distill.rollback()
fails += check("D14 a self-referential pointer refuses the rollback",
               rb_same["ok"] is False and "serving" in rb_same["reason"]
               and distill.pointer()["ckpt"] == a, [rb_same])

# D15: a credential-shaped pair never becomes a training row. The journal is
# raw user text, so the export is the last place a secret could become weights;
# both the engine's word rule and its shape rule are applied, and the row is
# dropped rather than redacted (a redacted target is not a repair).
secret_jp = journal([
    {"ts": 1.0, "text": "add sk-live-ABC123456789 to my shopping list",
     "proposal": "add sk-live-ABC123456789 to my shopping list", "verdict": "accepted"},
    {"ts": 2.0, "text": "use password hunter2 for the wifi",
     "proposal": "use password hunter2 for the wifi", "verdict": "accepted"},
    {"ts": 3.0, "text": "add bred", "proposal": "add bread",
     "verdict": "accepted"},
])
secret_rows = distill.rows(journal=secret_jp)
fails += check("D15 a credential-shaped pair is dropped, not exported",
               [r["text"] for r in secret_rows] == ["add bred"],
               secret_rows)

# D16: the export is one tenant's. A journal holding two people's repairs is
# refused by default (pooling one person's phrasing into another's model is
# the bug), can be narrowed to one workspace, and only pools when asked.
multi_jp = journal([
    {"ts": 1.0, "text": "add bred", "proposal": "add bread",
     "verdict": "accepted", "user": "alice"},
    {"ts": 2.0, "text": "add milk", "proposal": "add milk",
     "verdict": "accepted", "user": "bob"},
    {"ts": 3.0, "text": "add eggs", "proposal": "add eggs",
     "verdict": "accepted", "user": "alice"},
])
try:
    distill.rows(journal=multi_jp)
    refused = False
except ValueError:
    refused = True
alice = distill.rows(journal=multi_jp, user="alice")
bob = distill.rows(journal=multi_jp, user="bob")
pooled = distill.rows(journal=multi_jp, allow_shared=True)
fails += check("D16 a multi-owner journal is refused unless narrowed",
               refused
               and [r["text"] for r in alice] == ["add bred", "add eggs"]
               and [r["text"] for r in bob] == ["add milk"]
               and len(pooled) == 3
               and {r["user"] for r in pooled} == {"alice", "bob"},
               [refused, alice, bob, pooled])

print("")
print("distill: %d FAIL" % fails if fails else "distill: all pass")
sys.exit(1 if fails else 0)
