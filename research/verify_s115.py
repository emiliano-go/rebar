"""Verify §115: what a single stream's call costs, and what draft-and-verify buys.

Three kinds of check, because they fail in different ways.

    equivalence  a k-byte chunk must reproduce k single-byte steps, and a
                 rolled-back window must equal the window a fresh prefill builds
                 for the same prefix. Both are re-run live on the real
                 checkpoint: a serving loop that is fast because it computes a
                 different function is not a serving result, and the recorded
                 booleans would pass either way.
    exactness    the k=4 stream must be the k=1 stream, byte for byte, on rows
                 served live. This is the load-bearing claim of the section and
                 the one the first implementation got wrong, so it is measured
                 here rather than quoted.
    numbers      the recorded rows are checked as relations, never as absolutes:
                 a shared GPU makes rates meaningless, while launch count above
                 device time, device time below wall time, bf16 slower than fp32
                 at equal argmax, and both compile rows faster than eager are
                 claims that survive a noisy device.
"""

import json
import os
import sys

import numpy as np
import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import xtalk as X                      # noqa: E402
import faststream as FS                # noqa: E402
from faststream import Stepper, draft, ref, run   # noqa: E402
from xtalk_serve import load_arm, prompts         # noqa: E402

REPORT = os.path.join(REBAR, "..", "report.md")
RUNS = "/data/ornith-byte/runs"
MB4 = os.path.join(RUNS, "qa_mb4.pt")

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


def rec(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


torch.set_grad_enabled(False)
model, ck = load_arm(MB4)
name = X.skill_label("upper")
row = X.assemble(X.PHRASE["upper"][0] % b"aaaaa", name, b"AAAAA")[0]
row = row[:row.index(X.MARK_A) + 1]

# ------------------------------------------- 1. a chunk is k single-byte steps
for k in (2, 4, 8):
    for tag, chunk in (("letters", bytes([65 + i for i in range(k)])),
                       ("digits", bytes([48 + i % 10 for i in range(k)])),
                       ("same", bytes([65] * k))):
        sp = Stepper(model, False)
        sp.prime(row)
        seq = []
        for b in chunk:
            lg, _h, _t = sp.advance(torch.tensor([[b]], dtype=torch.long,
                                                 device="cuda"))
            seq.append(lg[0, 0].clone())
        sp2 = Stepper(model, False)
        sp2.prime(row)
        lg, _h, _t = sp2.advance(torch.tensor([list(chunk)], dtype=torch.long,
                                              device="cuda"))
        worst = max(float((seq[i] - lg[0, i]).abs().max()) for i in range(k))
        check(worst <= 1e-4,
              "k=%d %s: a chunk must reproduce k single steps, worst %.5f"
              % (k, tag, worst))

# -------------------------------------- 2. rollback equals a fresh prefill
base = Stepper(model, False)
base.prime(row)
chunk = bytes([65 + i for i in range(4)])
for commit in range(0, 5):
    sp = Stepper(model, False)
    sp.prime(row)
    sp.advance(torch.tensor([list(chunk)], dtype=torch.long, device="cuda"))
    sp.rollback(commit, 4)
    fresh = Stepper(model, False)
    fresh.prime(row + chunk[:commit])
    check(int(sp.st["t"]) == int(fresh.st["t"]),
          "commit %d: the carried counter must equal the fresh one, %s vs %s"
          % (commit, sp.st["t"], fresh.st["t"]))
    worst = 0.0
    for a, b in zip(sp.st["wbufs"], fresh.st["wbufs"]):
        n = min(int(a[0].shape[2]), int(b[0].shape[2]))
        worst = max(worst, float((a[0][:, :, -n:] - b[0][:, :, -n:]).abs().max()))
    check(worst <= 1e-4,
          "commit %d: a rolled-back window must equal a fresh prefill, got %.6f"
          % (commit, worst))

# ------------------------------------------------ 3. the served stream is exact
rng = np.random.default_rng(7)
rows = [prompts(t, 4, X.draw_payload(t, rng), X.skill_label(t))
        for t in ("upper", "reverse", "double")]
for r in rows:
    one = ref(model, r, 10)[0]
    four = run(model, r, 10, 4)["bytes"]
    check(one == four, "k=4 must serve the k=1 stream, %s vs %s"
          % (one.hex(), four.hex()))
    check(one and len(four) <= 10, "a served stream is bounded by n_gen")

# one round of the loop commits a byte the trunk agrees with
sp = Stepper(model, False)
sp.prime(rows[0][:-1])
lg, hid, _t = sp.advance(torch.tensor([[rows[0][-1]]], dtype=torch.long,
                                      device="cuda"))
pend, pend_h = int(lg[0, 0].argmax()), hid[0, 0]
d = [pend] + [int(x) for x in draft(model, pend_h[None], 4)[:, 0]]
lg, hid, _t = sp.advance(torch.tensor([d], dtype=torch.long, device="cuda"))
check(d[0] == pend, "the first draft must be the trunk's own byte")
check(len(d) == 4, "the round must feed k=4 bytes from k-1 drafts plus the trunk")

# ------------------------------------------------- 4. the recorded numbers
sc = {r["stage"]: r for r in rec(os.path.join(RUNS, "step_cost.out"))}
split = sc["split"]
check(split["kernels_per_call"] > 500,
      "a byte must cost hundreds of launches, got %s" % split["kernels_per_call"])
check(split["device_ms_per_call"] < split["wall_ms_per_call"],
      "device time must sit below wall time or the split is mislabelled")
check(split["dispatch_share"] > 0.5,
      "most of the call must be dispatch, got %s" % split["dispatch_share"])
times = [r["ms"] for r in rec(os.path.join(RUNS, "step_cost.out"))
         if r["stage"] == "shape"]
check(max(times) / min(times) < 1.4,
      "the cost must be flat in length, got %s" % sorted(times))

bf = [r for r in rec(os.path.join(RUNS, "step_cost.out"))
      if r["stage"] == "bf16"][0]
check(bf["argmax_agree"] == bf["of"],
      "the bf16 comparison must be on identical argmax, got %s/%s"
      % (bf["argmax_agree"], bf["of"]))
check(bf["speedup"] < 1.0,
      "bf16 must read slower, since the call is dispatch-bound, got %s"
      % bf["speedup"])

cp = [r for r in rec(os.path.join(RUNS, "compile_probe.out"))
      if r.get("mode") == "default"][0]
check(cp["speedup"] > 2.5,
      "fusing a fixed-shape step must beat 2.5x, got %s" % cp["speedup"])
check(cp["argmax_agree"] == cp["of"],
      "the compiled step must produce the same bytes")

fl = rec(os.path.join(RUNS, "faststream_long.out"))
long_b = {(r["k"], r["compiled"]): r for r in fl if r["stage"] == "bench"}
for k in (1, 4):
    if (k, False) in long_b and (k, True) in long_b:
        check(long_b[(k, True)]["ms_per_call"] < long_b[(k, False)]["ms_per_call"],
              "k=%d: the saturated window must compile faster than eager" % k)

fs = rec(os.path.join(RUNS, "faststream.out"))
bench = {(r["k"], r["compiled"]): r for r in fs if r["stage"] == "bench"}
exact = {r["k"]: r for r in fs if r["stage"] == "exact"}
check(exact[4]["same_as_k1"] == exact[4]["of"],
      "the recorded exactness must be complete, got %s/%s"
      % (exact[4]["same_as_k1"], exact[4]["of"]))
check(bench[(4, False)]["bytes_per_call"] > bench[(1, False)]["bytes_per_call"],
      "a verified round must carry more than one byte per call")
check(bench[(4, False)]["bytes_per_s_per_stream"]
      < 2.0 * bench[(1, False)]["bytes_per_s_per_stream"],
      "and must not double the stream, or the section's 1.08x is wrong")

sp_rec = rec(os.path.join(RUNS, "spec_probe.out"))
ag = [r for r in sp_rec if r["stage"] == "agreement" and r["ckpt"] == "qa_mb4.pt"]
check(len(ag) == 2, "two wordings must be recorded for the agreement probe")
for r in ag:
    check(r["a2"] > 0.5, "teacher-forced agreement at offset 2 must exceed 0.5")
    check(r["a2"] > r["a3"] > r["a4"],
          "agreement must decay with offset, got %s" % [r["a2"], r["a3"], r["a4"]])

sc2 = rec(os.path.join(RUNS, "state_check.out"))
check(all(r["max_abs_kv_diff"] < 1e-4 for r in sc2),
      "every rollback length must reproduce a fresh window")
check(all(r["t_carried"] == r["t_fresh"] for r in sc2),
      "and carry the same position counter")

cg = rec(os.path.join(RUNS, "chunk_gate.out"))
check(all(r["argmax_agree"] == r["of"] for r in cg),
      "every chunk in the gate must reproduce its steps")
check(all(r["max_abs_logit_diff"] <= 1e-4 for r in cg),
      "and match the logits, not only the argmax")

# the draft is aligned right and still weak on the model's own text
cells = {(r["offset"], r["vote"]): r["agree"]
         for r in rec(os.path.join(RUNS, "align_probe.out"))
         if r["stage"] == "cell"}
check(len(cells) == 9, "the alignment table must be 3 offsets by 3 votes")
for o in (2, 3, 4):
    row = {v: a for (oo, v), a in cells.items() if oo == o}
    check(row[o - 2] >= max(row.values()) - 1e-9,
          "offset %d: the cell the loop needs must be the highest in its row,"
          " got %s" % (o, row))
    check(row[o - 2] < 0.5,
          "offset %d: served agreement must sit far below the teacher-forced"
          " number, got %s" % (o, row[o - 2]))

# ------------------------------------------------------------- 5. the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 115.")
tail = doc[start:]
end = tail.index("\n- **G8") if "\n- **G8" in tail else len(tail)
body = tail[:end]
for phrase in ("1,077", "bf16", "recompile_limit", "8.8 nats", "18 of 18",
               "rollback", "rollouts"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 115.") == 1, "the section must appear exactly once")
check("amended by §115" in doc, "the ledger entry must record that G85 was run")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
