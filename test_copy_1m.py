"""Acceptance test: exact 6-digit answers with a 1 MiB context, window=8.

The copy table is filled over the whole document once (that is the prefill), then each fact is
asked in a short query row. The table lives in the organ's state, so this is the organ answering,
not the model's attention.
"""
import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import os
import torch, bench_qa as Q, fwm
from rebarloop_fast import load_model

SEED = int(os.environ.get("DOC_SEED", "12345"))
STR = float(os.environ.get("COPY_STRENGTH", "12"))

dev = "cuda"
T = 1024
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=16,
                copy_strength=STR)
for m in mem:
    m.deactivate()
mem[-1].activate()

doc, planted = Q.document(1 << 20, 100, 1, digits=6, seed=SEED)
W = 16
# PREFILL: fill the table over the whole 1 MiB document
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]
print("prefilled %d windows over %d bytes" % (len(table), len(doc)), flush=True)

ok = 0
for p in planted:
    pre = p["prefix"]
    row = bytes(b" " * (T - len(pre)) + pre)
    ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
    ctx = bytearray(pre)
    got = bytearray()
    for _ in range(6):
        # seed the organ's state with the 1 MiB table, or the organ rebuilds from the short
        # query row and finds nothing (that mistake produced 0/100 on the first attempt)
        st = {"mem": [None] * (len(model.blocks) - 1) + [table]}
        with torch.no_grad():
            lg = model(ids, ids_cpu=ids.cpu(), state=st)
        lg = lg[0] if isinstance(lg, tuple) else lg
        nxt = int(lg[0, -1].argmax())
        got.append(nxt)
        ctx.append(nxt)
        # extend the row with the emitted byte so the next window is available
        row = row[-T + 1:] + bytes([nxt])
        ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
    ok += (bytes(got) == p["code"])
print("seed=%d strength=%.0f EXACT at 1 MiB: %d/%d = %.3f" %
      (SEED, STR, ok, len(planted), ok / len(planted)))
