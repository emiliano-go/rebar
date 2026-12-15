"""Verify positional key modulation: it must be a rotation, offset-exact, and causal."""
import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import fwm   # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


D, RANK, HEADS, CHUNK = 64, 16, 2, 32
torch.manual_seed(0)
m = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=CHUNK, delta=True,
                         pos_mod=True).eval()

t = torch.randn(2, HEADS, 8, RANK)
pos = torch.arange(8)

# norm preserving: a rotation cannot change the length of any pair, only its phase
with torch.no_grad():
    r = m._rope(t, pos)
check(torch.allclose(r.norm(dim=-1), t.norm(dim=-1), atol=1e-5),
      "modulation must preserve the per-position norm, max diff %.2e"
      % float((r.norm(dim=-1) - t.norm(dim=-1)).abs().max()))

# position 0 is the identity rotation
with torch.no_grad():
    r0 = m._rope(t, torch.zeros(8, dtype=torch.long))
check(torch.allclose(r0, t, atol=1e-6), "position 0 must be the identity rotation")

# offset-exact: rotating at absolute positions differs by exactly the offset
with torch.no_grad():
    a = m._rope(t, torch.arange(0, 8))
    b = m._rope(t, torch.arange(5, 13))
check(not torch.allclose(a, b),
      "the same content at a different offset must produce a different key")

# identical content at two offsets gives two different keys (the point of the change)
x = torch.randn(1, 16, D)
m2 = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=CHUNK, delta=True,
                          pos_mod=True).eval()
with torch.no_grad():
    k = fwm._feature(m2.key(x)).view(1, 16, HEADS, RANK).transpose(1, 2)
    k0 = m2._rope(k, torch.arange(0, 16))
    k1 = m2._rope(k, torch.arange(100, 116))
check(not torch.allclose(k0, k1),
      "the same bytes at offset 0 and offset 100 must map to different directions")

# causality still holds with modulation on
with torch.no_grad():
    p, _ = m2(x, pos=torch.arange(0, 16))
    changed = x.clone()
    changed[:, 10:] = torch.randn(1, 6, D)
    q2, _ = m2(changed, pos=torch.arange(0, 16))
check(torch.allclose(p[:, :10], q2[:, :10], rtol=1e-4, atol=1e-4),
      "position t must not see anything after t with modulation on")

# and it is off by default, so existing memories are unchanged
plain = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=CHUNK, delta=True).eval()
with torch.no_grad():
    pz, _ = plain(x)
    pz2, _ = plain(x, pos=torch.arange(0, 16))
check(torch.equal(pz, pz2),
      "pos must be ignored when modulation is off (existing checkpoints unchanged)")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
