"""Per fact: was the lookup found, and did the model follow it?

Separates "no lookup" from "lookup ignored" -- the last distinction between 0.24 and 1.0 at 1 MiB.
"""
import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, bench_qa as Q, fwm
from rebarloop_fast import load_model

dev = "cuda"
T = 1024
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
import os
STR = float(os.environ.get("COPY_STRENGTH", "12"))
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=16,
                copy_strength=STR)
for m in mem:
    m.deactivate()
mem[-1].activate()

doc, planted = Q.document(1 << 20, 100, 1, digits=6)
W = 16
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]

found = followed = exact = 0
per_step_found = [0]*6
per_step_followed = [0]*6
per_step_right = [0]*6
for p in planted:
    pre = p["prefix"]
    row = bytes(b" " * (T - len(pre)) + pre)
    ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
    got = bytearray()
    had = True
    for k in range(6):
        st = {"mem": [None] * (len(model.blocks) - 1) + [table]}
        with torch.no_grad():
            out = model(ids, ids_cpu=ids.cpu(), state=st)
        lg = out[0] if isinstance(out, tuple) else out
        b = int(mem[-1].last_bias[0, -1])
        pred = int(lg[0, -1].argmax())
        per_step_found[k] += (b >= 0)
        per_step_followed[k] += (b >= 0 and pred == b)
        per_step_right[k] += (pred == p["code"][k])
        if k == 0:
            found += (b >= 0)
            followed += (b >= 0 and pred == b)
            had = (b >= 0)
        got.append(pred)
        row = row[-T + 1:] + bytes([pred])
        ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
    exact += (bytes(got) == p["code"])
n = len(planted)
print("strength %.0f" % STR)
print("lookup found (first byte): %d/%d = %.2f" % (found, n, found / n))
print("model followed the lookup : %d/%d = %.2f" % (followed, n, followed / n))
print("completed exact answer    : %d/%d = %.2f" % (exact, n, exact / n))
for k in range(6):
    print("  byte %d: found %3d  followed %3d  right %3d" %
          (k, per_step_found[k], per_step_followed[k], per_step_right[k]))
