"""Stress the 2-way index: capacity, eviction count, reset, clone independence.

The verifier for associativity checks one collision. This one fills the table to its
exact capacity and one past it, so an off-by-one in the set arithmetic or a clone that
shares storage shows up as a miss rather than as a plausible score.

With 32 sets and 2 ways, keys k and k+32 share a set, so keys 0..63 fill every way of
every set exactly once, and key 64 must evict exactly one of them.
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


BITS = 6                       # 64 slots, 32 sets at 2 ways
CAP = 1 << BITS


def fill(pi, keys):
    k = torch.as_tensor(keys, dtype=torch.long)
    v = k.float().unsqueeze(-1)
    pi.store(k, v, positions=k.clone())


# ------------------------------------------------------- exactly full: all survive
pi = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=2)
keys = list(range(CAP))
fill(pi, keys)
_, hit = pi.retrieve(torch.as_tensor(keys, dtype=torch.long))
check(int(hit.sum()) == CAP,
      "a 2-way table must hold exactly its capacity: %d of %d survived"
      % (int(hit.sum()), CAP))

# ------------------------------------------------------------ one past: exactly one loss
pi2 = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=2)
keys2 = list(range(CAP + 1))
fill(pi2, keys2)
_, hit2 = pi2.retrieve(torch.as_tensor(keys2, dtype=torch.long))
lost = (CAP + 1) - int(hit2.sum())
check(lost == 1,
      "one key past capacity must evict exactly one, lost %d of %d"
      % (lost, CAP + 1))

# the survivor of the overfilled set is the LATER write
_, hit_last = pi2.retrieve(torch.tensor([CAP]))
check(bool(hit_last[0]), "the most recent write must survive")

# ------------------------------------------------------------- direct-mapped loses half
# 2x capacity for a direct-mapped table means 2*CAP keys, not CAP: keys 0..CAP-1
# occupy CAP distinct slots and collide with nothing
pi1 = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=1)
keys1 = list(range(CAP * 2))
fill(pi1, keys1)
_, hit1 = pi1.retrieve(torch.as_tensor(keys1, dtype=torch.long))
check(int(hit1.sum()) == CAP,
      "a direct-mapped table at 2x its capacity must keep %d, kept %d"
      % (CAP, int(hit1.sum())))

# ------------------------------------------------------------------------ reset
pi3 = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=2)
fill(pi3, [1, 2, 3])
pi3.reset()
_, hit3 = pi3.retrieve(torch.tensor([1, 2, 3]))
check(int(hit3.sum()) == 0, "reset must clear every way")

# -------------------------------------------------------- clone is independent
a = PersistentIndex(table_bits=BITS, d=1, device="cpu", ways=2)
fill(a, [7, 39])
b = a.clone()
fill(b, [8, 40])
_, bhit = b.retrieve(torch.tensor([7, 39, 8, 40]))
_, ahit = a.retrieve(torch.tensor([8, 40]))
check(bool(bhit.all()), "the clone must see both its own and the inherited keys")
check(int(ahit.sum()) == 0, "writing to a clone must not touch the original")

# ------------------------------------------------------------- values are distinct
pi4 = PersistentIndex(table_bits=BITS, d=2, device="cpu", ways=2)
k4 = torch.tensor([9, 41, 13, 45])
v4 = torch.arange(8, dtype=torch.float32).reshape(4, 2)
pi4.store(k4, v4, positions=torch.tensor([90, 91, 92, 93]))
got, h4 = pi4.retrieve(k4)
check(bool(h4.all()), "all four keys must be found")
check(torch.equal(got, v4), "each key must return its own vector")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
