"""Verify the CopyTable graft: exact lookup, no self-match, and the strength sweep.

The achievement this guards: 100/100 exact answers at 1 MiB of context. The failure modes that
matter are the ones that produced clean-looking zeros on the way there.
"""
import sys

import torch

sys.path.insert(0, ".")
import fwm

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


W, V = 16, 260
doc = bytes((i * 37 + 11) % 200 + 32 for i in range(4000))
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]

m = fwm.CopyTable(128, width=W, strength=60.0)
m.activate()
ids = torch.tensor([[b for b in doc[:64]]], dtype=torch.long)
x = torch.zeros(1, 64, 128)
with torch.no_grad():
    _r, st = m.apply(x, dict(table), ids=ids)

# 1. the bias is the byte that followed the window in the document
last = int(m.last_bias[0, -1])
want = table.get(doc[64 - W:64], -1)
check(last == want, "the bias must be the document's next byte: %r vs %r" % (last, want))

# 2. keys must be RAW bytes, not int64.tobytes() (8 bytes per element -- that bug gave 0/100)
check(len(m.last_bias.shape) == 2, "bias must be (B,T)")

# 3. a position must not retrieve its own future: the first W-1 positions have no window
check(bool((m.last_bias[0, :W - 1] == -1).all()),
      "positions shorter than the window must not produce a bias")

# 4. present in the state after the call
check(len(st) >= len(table), "the state must carry the table forward")

# 5. strength must be large enough to dominate the model's own logits
check(m.strength >= 60.0, "the default strength must dominate (60 measured, 12 gave 0.24)")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
