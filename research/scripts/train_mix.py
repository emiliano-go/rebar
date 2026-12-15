"""Phase 2: fit the mix weight on a train half of the facts, report the held-out half.

The working retrieval path adds `index_w` to the logit of the retrieved byte. Until
now that weight was hard-wired at 100 from a sweep on the same 32 questions that were
then reported, a number fitted on the test set. This fits it on one half and scores
the other, which is the only way to know whether the right strength generalises or is
an artifact of the questions.
"""
import argparse
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
from rebarloop_fast import load_model
from v6 import PersistentIndex

dev = "cuda"
ap = argparse.ArgumentParser()
ap.add_argument("--total", type=int, default=1024 * 1024)
ap.add_argument("--facts", type=int, default=64)
ap.add_argument("--bits", type=int, default=23)
ap.add_argument("--ways", type=int, default=2)
ap.add_argument("--key_order", type=int, default=16)
ap.add_argument("--grid", default="4,20,50,100,200,400,800")
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/ro_next2_fixed.pt")
a = ap.parse_args()

NOCOPY = lambda k, lg: (None, None)  # noqa: E731

doc, planted = Q.document(a.total, a.facts, 1)
rows, _cues = Q.windows(doc, planted, Q.__dict__.get("SEQ", 1024))
model = load_model(a.ckpt)
model.use_index = True          # the checkpoint's arm leaves it off
model.index_val = "byte"
model.key_order = a.key_order
pi = PersistentIndex(table_bits=a.bits, d=1, device=dev, ways=a.ways)

step = 4096
st = {}
t0 = time.perf_counter()
with torch.no_grad():
    starts = list(range(0, len(doc) - step + 1, step))
    for lo in starts:
        ids = torch.as_tensor(np.frombuffer(doc[lo:lo + step], dtype=np.uint8)[None]
                              .astype(np.int64)).to(dev)
        model(ids, ids_cpu=ids.cpu(), persistent_index=pi, state=st, state_out=st)
fill_s = time.perf_counter() - t0

# decoding must not write: without this the first arm stores its own generated
# spans over the facts, and every later arm reads a corrupted index (which is
# exactly how a w=100 pass returned spaces after a w=4 pass).
pi.read_only = True
# the same probe the bench uses: does the key at the end of each question hit?
with torch.no_grad():
    r_ids = torch.as_tensor(rows.astype(np.int64)).to(dev)
    kq = model.pack_keys(r_ids)[:, -1]
    _v, hitq = pi.retrieve(kq)
print(json.dumps({"stage": "seen", "hit_frac": float(hitq.float().mean()),
                  "use_index": bool(getattr(model, "use_index", False)),
                  "rows": int(rows.shape[0])}))
half = len(planted) // 2
grid = [float(x) for x in a.grid.split(",")]
curve = []
for w in grid:
    model.index_w = w
    tr = Q.run_arm(lambda r: Q.graft_step(model, r, pi), rows[:half], 6, NOCOPY)
    te = Q.run_arm(lambda r: Q.graft_step(model, r, pi), rows[half:], 6, NOCOPY)
    s_tr = Q.score(tr["answers"], planted[:half])
    s_te = Q.score(te["answers"], planted[half:])
    if w == grid[0] or w == 100.0:
        print(json.dumps({"stage": "peek", "w": w,
                          "ans": [x.decode("latin1") for x in tr["answers"][:4]],
                          "want": [p["code"].decode() for p in planted[:4]]}))
    curve.append({"w": w, "train_exact": s_tr["exact_frac"],
                  "held_exact": s_te["exact_frac"],
                  "held_digits": s_te["mean_digits_right"]})
    print(json.dumps(curve[-1]), flush=True)

best = max(curve, key=lambda r: (r["train_exact"], -abs(r["w"] - 100)))
print(json.dumps({"stage": "best", "w": best["w"],
                  "train_exact": best["train_exact"],
                  "held_exact_at_best": best["held_exact"],
                  "hardwired_100_held": [c for c in curve if c["w"] == 100.0][0]["held_exact"]
                  if any(c["w"] == 100.0 for c in curve) else None,
                  "fill_s": round(fill_s, 1), "facts": len(planted)}))
