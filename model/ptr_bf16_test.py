"""Pointer head under bf16 autocast: the copy-side scatter must not mismatch.

The failure this pins: under autocast the pointer scores and the softmax come
back in different dtypes (matmul is bf16, softmax promotes to fp32), and the
copy accumulator used to be allocated as `logits.dtype`. `scatter_add_`
requires its source to match the destination, so the pointer path raised a
dtype error exactly when autocast was on - which is the configuration training
runs in. The accumulator is fp32 by contract now, and this test drives the
pointer path under autocast to prove it.

Runs on CUDA when available, CPU autocast otherwise; the arithmetic is the
same and the scatter rule is device-independent.
"""
import os
import sys

try:
    import torch
except Exception:
    print("PTRBF16-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "training"))

import train_intent as T  # noqa: E402
from v6 import Rebar6  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def tiny():
    torch.manual_seed(3)
    m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
               pointer_head=1)
    T.set_geometry(m, 4096, carry=4096, tile=512, summary=0, pointer=1)
    m.eval()
    return m


m = tiny()
g = torch.Generator().manual_seed(5)
ids = torch.randint(0, 256, (1, 192), generator=g)
ids[0, 0] = 256
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    m = m.to(dev)
    ids = ids.to(dev)

# The pointer path, under autocast, must produce finite logits rather than a
# scatter dtype error. A gate that is open (default) still runs the copy
# accumulator; bias it open explicitly so the mixture is not degenerate.
with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16):
    m.ptr_gate.bias.fill_(0.0)
    out = m(ids)[0]
gate("autocast bf16 pointer forward is finite",
     bool(torch.isfinite(out).all()), out.dtype)

# Why the accumulator is fp32: under autocast, softmax returns fp32 while the
# logits tensor is bf16, and scatter_add_ refuses the mismatch. This is the
# exact arithmetic the old construction performed, so the gate documents the
# failure rather than trusting that the forward above happens to hit it.
dest = torch.zeros(1, 3, 32, dtype=torch.bfloat16)
src = torch.softmax(torch.randn(1, 3, 32), dim=-1)
idx = torch.zeros(1, 3, 1, dtype=torch.long)
try:
    dest.scatter_add_(2, idx, src)
    mismatched = False
except RuntimeError:
    mismatched = True
gate("bf16 destination + fp32 softmax is the mismatch being guarded",
     mismatched)

# The mixture is a distribution in fp32 after the pointer block renormalises,
# whatever autocast did to the matmuls.
with torch.no_grad():
    p = out[0, -1].float().exp()
gate("last position sums to 1 after pointer mixture",
     bool(abs(float(p.sum()) - 1.0) < 1e-3), float(p.sum()))

# The pointer's auxiliary CE path is exercised under autocast too: it gathers
# from the softmax and writes into a query-dtype buffer, the second place a
# dtype mismatch could hide.
m2 = tiny()
if dev == "cuda":
    m2 = m2.to(dev)
aux = torch.full((1, 192), -1, dtype=torch.long, device=ids.device)
aux[0, 60] = 30
aux[0, 61] = 31
m2.ptr_aux_full = aux
m2.ptr_aux_weight = 1.0
m2.train()
try:
    with torch.autocast(device_type=dev, dtype=torch.bfloat16):
        _ = m2(ids)[0]
        term = T.ptr_aux_term(m2)
    gate("autocast bf16 pointer aux term is finite",
         term is not None and bool(torch.isfinite(term)), term)
except RuntimeError as exc:
    gate("autocast bf16 pointer aux term is finite", False, str(exc))

print("FAILURES: %d" % len(FAILS) if FAILS else "PTRBF16-OK")
sys.exit(1 if FAILS else 0)
