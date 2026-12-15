"""Verify the engram table: inert, correctly hashed, and able to learn a lookup.

The claims that matter, in order of how much damage getting them wrong would do:

    inert      an attached-but-inactive engram is bit-identical to no engram
    gate       a gate of 0 contributes exactly nothing even when active
    shifts     the order-k hash must look at the k bytes ENDING at each position
    learns     a hashed table can actually fit a mapping (otherwise it is decor)
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import engram                          # noqa: E402
from runwide import ARM_OVERRIDES      # noqa: E402
from v6 import Rebar6                   # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


# ------------------------------------------------------------------- inert
torch.manual_seed(0)
model = Rebar6(d=64, layers=2, heads=2, tile=1024,
              **ARM_OVERRIDES["lean"]).to("cpu").eval()
ids = torch.randint(33, 126, (1, 32), dtype=torch.long)
with torch.no_grad():
    before, _ = model(ids, ids_cpu=ids)
eng = engram.build(model, bits=12)
with torch.no_grad():
    after, _ = model(ids, ids_cpu=ids)
check(torch.equal(before, after),
      "an attached but inactive engram must leave the model bit-identical")

eng.activate()
with torch.no_grad():
    still, _ = model(ids, ids_cpu=ids)
check(torch.equal(before, still),
      "an active engram with gate 0 must still contribute exactly nothing")

with torch.no_grad():
    eng.gate.fill_(8.0)
    moved = eng.apply(torch.zeros(1, 32, 64), ids)
check(float(moved.abs().sum()) > 0.0,
      "an open gate with a non-zero projection must change the residual")

# --------------------------------------------------------------- the shifts
small = engram.Engram(d=8, orders=(2,), dim=2, bits=8)
probe = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
h2 = small.hash_ids(probe)[0]
check(int(h2[0, 3]) == (3 * 1000003 + 4 + 2 * 7919) % 256,
      "a 2-gram hash at position 3 must fold ids[2]=3 then ids[3]=4 plus the salt, got %d"
      % int(h2[0, 3]))
check(int(h2[0, 0]) == (1 + 2 * 7919) % 256,
      "at position 0 the 2-gram must degrade to the single current byte")
h3 = engram.Engram(d=8, orders=(3,), dim=2, bits=8).hash_ids(probe)[0]
check(int(h3[0, 3]) == (((2 * 1000003 + 3) * 1000003 + 4) + 3 * 7919) % 256,
      "a 3-gram hash at position 3 must fold ids[1], ids[2], ids[3] plus the per-order salt")

# ------------------------------------------------------------ it can learn
# a pure lookup: the 2-gram determines one of four classes
torch.manual_seed(1)
tok = torch.randint(4, 20, (256, 3), dtype=torch.long)
tgt = (tok[:, 1] + tok[:, 2]).remainder(4)
look = engram.Engram(d=4, orders=(2,), dim=4, bits=10)
look.activate()
with torch.no_grad():
    look.gate.fill_(4.0)
opt = torch.optim.Adam(look.parameters(), lr=0.05)
loss0 = loss1 = None
for step in range(400):
    pred = look(tok)[:, -1]
    loss = torch.nn.functional.cross_entropy(pred, tgt)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 0:
        loss0 = loss.detach().item()
    loss1 = loss.detach().item()
check(loss1 < 0.5 * loss0,
      "the hashed table must be able to fit a lookup: %.3f -> %.3f" % (loss0, loss1))

# ------------------------------------------------------------- accounting
cheap = engram.Engram(d=128, bits=16)
c = cheap.count()
check(c["total"] == 3 * 65536 * 4 + 4 * 3 * 128 + 1,
      "the parameter count must match the table arithmetic, got %d" % c["total"])
check(c["total"] < 1_000_000,
      "at bits=16 the engram must stay well under the trunk, got %d" % c["total"])

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
