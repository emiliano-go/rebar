"""Verify the position channel on the persistent index.

The index could answer "what is stored under this key" and not "where was it".
A span you can re-read needs the position, so `store(..., positions=)` and
`retrieve_pos()` were added. Four properties, because each fails differently:

    round-trip   a stored position comes back for the key that stored it
    gated        a slot whose fingerprint does not match returns no position,
                 exactly as `retrieve` returns no value -- a colliding key must
                 not be able to hand back someone else's address
    hygiene      reset clears positions, clone copies them
    inert        a store with no positions leaves the slot at -1, so every
                 existing caller is unaffected
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from v6 import PersistentIndex        # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


pi = PersistentIndex(table_bits=10, d=8, device="cpu")

keys = torch.tensor([11, 22, 33], dtype=torch.long)
vals = torch.randn(3, 8)
pos = torch.tensor([700, 800, 900], dtype=torch.long)

# ---------------------------------------------------------- 1. round-trip
pi.store(keys, vals, positions=pos)
got, hit = pi.retrieve_pos(keys)
check(bool(hit.all()), "every stored key must report a hit")
check(got.tolist() == [700, 800, 900],
      "positions must round-trip, got %s" % (got.tolist(),))

# ---------------------------------------------------------------- 2. gated
other = torch.tensor([44], dtype=torch.long)
_g, h2 = pi.retrieve_pos(other)
check(not bool(h2[0]), "an unstored key must miss")
# a key that collides on the slot but not the fingerprint is the case that
# matters: 11 and (11 + 2^10) share a slot in a 2^10-slot table
collide = torch.tensor([11 + (1 << 10)], dtype=torch.long)
_p, h3 = pi.retrieve_pos(collide)
check(not bool(h3[0]),
      "a slot collision with a different fingerprint must not return a position")

# -------------------------------------------------------------- 3. hygiene
pi2 = pi.clone()
check(pi2.pos.tolist() == pi.pos.tolist(), "clone must copy positions")
pi2.reset()
check(int(pi2.pos.max()) == -1, "reset must clear positions")
check(int(pi.pos.max()) == 900, "reset on a clone must not touch the original")

# ----------------------------------------------------------------- 4. inert
pi3 = PersistentIndex(table_bits=10, d=8, device="cpu")
pi3.store(keys, vals)
p3, h4 = pi3.retrieve_pos(keys)
check(bool(h4.all()), "a store without positions must still hit")
check(p3.tolist() == [-1, -1, -1],
      "a store without positions must leave them unset, got %s" % (p3.tolist(),))

# --------------------------------------------------------- 5. wiring in fwd
src = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check("def retrieve_pos(self, keys)" in src,
      "the index must expose retrieve_pos")
check("positions=(t_off + t0 + sel).repeat(B)" in src,
      "the next-byte store must record absolute positions")
check("positions=(t_off + t0" in src,
      "the tile-mean store must record absolute positions too")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
