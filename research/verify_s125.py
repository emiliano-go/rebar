"""Verify 2-way set associativity in the persistent index.

Why this exists: at 2^22 slots and 1.04 M keys, a direct-mapped table loses about
12 % of entries to collision -- measured as 0.906 `seen` and 0.656 exact on a
1 MiB document. Two ways per set cut that to the square of the occupancy, which
measured 0.8125 exact at the SAME memory, and 0.9688 at 2^23.

The properties, asserted on behaviour rather than on the flag:

    collision   two keys in one set must both survive with 2 ways
    eviction    with 1 way, the second write must evict the first
    round trip  the value and the position must come back with the key
    clone       a copy must keep the associativity
    default     ways defaults to 1, so every existing run is unchanged
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from v6 import PersistentIndex   # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


BITS = 6                      # 64 slots; with 2 ways, 32 sets
SETS = (1 << BITS) // 2
k0, k1 = 5, 5 + SETS          # same set under 2-way, same slot under 1-way

# ------------------------------------------------------------ 2 ways: both live
pi = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=2)
pi.store(torch.tensor([k0, k1]), torch.tensor([[1.0], [2.0]]),
         positions=torch.tensor([100, 200]))
vals, hits = pi.retrieve(torch.tensor([k0, k1]))
check(bool(hits[0, 0]) and bool(hits[1, 0]),
      "with 2 ways, two keys in the same set must both be found")
check(float(vals[0, 0]) == 1.0 and float(vals[1, 0]) == 2.0,
      "each key must return its own value, got %s" % (vals.flatten().tolist(),))
pos, phit = pi.retrieve_pos(torch.tensor([k0, k1]))
check(bool(phit[0]) and bool(phit[1]) and pos.tolist() == [100, 200],
      "each key must return its own position, got %s" % (pos.tolist(),))

# --------------------------------------------------------- 1 way: the second evicts
# a direct-mapped table collides on k and k+size, not on k and k+sets
k1d = k0 + (1 << BITS)
pi1 = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=1)
pi1.store(torch.tensor([k0, k1d]), torch.tensor([[1.0], [2.0]]),
          positions=torch.tensor([100, 200]))
v1, h1 = pi1.retrieve(torch.tensor([k0, k1d]))
check(int(h1.sum()) == 1,
      "with 1 way the two keys share a slot, so exactly one must survive, got %d"
      % int(h1.sum()))
check(float(v1[1, 0]) == 2.0,
      "the survivor must be the later write, got %s" % (v1.flatten().tolist(),))

# ---------------------------------------------------------------- clone keeps it
c = pi.clone()
check(c.ways == 2, "a clone must keep the associativity, got %r" % (c.ways,))
cv, ch = c.retrieve(torch.tensor([k0, k1]))
check(bool(ch.all()), "a clone must still find both keys")

# ------------------------------------------------------------------- default 1
check(PersistentIndex(table_bits=8, d=4, device="cpu").ways == 1,
      "ways must default to 1 so existing runs are bit-identical")
try:
    PersistentIndex(table_bits=8, d=4, device="cpu", ways=3)
    check(False, "an unsupported way count must fail loudly")
except ValueError:
    check(True, "")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
