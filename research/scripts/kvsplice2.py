"""How far back can the model copy from its own window? Sweep the evidence distance.

kvsplice.py showed that evidence placed ~400 bytes before the cue is not copied at all,
with the index off and the document distance irrelevant. This sweeps how much of the
preceding text is carried, so "it cannot copy" can be told apart from "its band is short".
"""
import argparse
import json
import sys
import numpy as np
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
from rebarloop_fast import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/ro_next2_fixed.pt")
ap.add_argument("--facts", type=int, default=32)
ap.add_argument("--backs", default="0,8,16,40,120,400")
a = ap.parse_args()

dev = "cuda"
T = 1024
doc, planted = Q.document(1 << 20, a.facts, 1)
model = load_model(a.ckpt)
model.use_index = False          # no index: this measures attention alone

def pad(tail: bytes) -> np.ndarray:
    tail = tail[-T:]
    return np.frombuffer(b" " * (T - len(tail)) + tail, dtype=np.uint8).copy()

def arm(back: int):
    rows = []
    for p in planted:
        pre = p["prefix"]
        at = p["at"]
        head = doc[max(0, at - back):at + 8]
        rows.append(pad(head + b"\n" + pre))
    got = Q.run_arm(lambda r: Q.graft_step(model, r, None), np.stack(rows), 6,
                    lambda k, lg: (None, None))
    s = Q.score(got["answers"], planted)
    return {"back": back, "exact_frac": s["exact_frac"],
            "first_byte_frac": s["first_byte_frac"],
            "sample": [a.decode("latin1") for a in got["answers"][:3]]}

for back in [int(x) for x in a.backs.split(",")]:
    print(json.dumps({"ckpt": a.ckpt.split("/")[-1], **arm(back)}, default=str),
          flush=True)
