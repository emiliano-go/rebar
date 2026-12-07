"""Verify the fast-weight memory against its recurrence, and that it is causal and inert.

Three checks come straight from the reference module's own test file, because they are the
ones that catch the mistakes this family is prone to:

    recurrence   the chunked form must equal the naive step-by-step sum
    causality    position t must not see anything after t
    state        carrying the state across two calls must equal one call over both

And one that is ours: an attached-but-inactive memory must leave the model bit-identical.
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import fwm                              # noqa: E402
from runwide import ARM_OVERRIDES       # noqa: E402
from v6 import Rebar6                    # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


# -------------------------------------------------------------- recurrence
torch.manual_seed(0)
mem = fwm.FastWeightMemory(8, rank=4, heads=2, chunk=4).eval()
x = torch.randn(1, 9, 8)
with torch.no_grad():
    out, _ = mem(x)
    q = fwm._feature(mem.query(x).view(1, 9, 2, 4).transpose(1, 2))
    k = fwm._feature(mem.key(x).view(1, 9, 2, 4).transpose(1, 2))
    v = mem.value(x).view(1, 9, 2, 4).transpose(1, 2)
    S = torch.zeros(1, 2, 4, 4)
    z = torch.zeros(1, 2, 4)
    steps = []
    for t in range(9):
        S = S + torch.einsum("bhr,bhd->bhrd", k[:, :, t], v[:, :, t])
        z = z + k[:, :, t]
        num = torch.einsum("bhr,bhrd->bhd", q[:, :, t], S)
        den = torch.einsum("bhr,bhr->bh", q[:, :, t], z)
        steps.append(num / (den[..., None] + mem.eps))
    expected = mem.out(torch.stack(steps, dim=2).transpose(1, 2).reshape(1, 9, 8))
check(torch.allclose(out, expected, rtol=1e-4, atol=1e-4),
      "the chunked form must equal the naive recurrence, max diff %.2e"
      % float((out - expected).abs().max()))

# ---------------------------------------------------------------- causality
with torch.no_grad():
    changed = x.clone()
    changed[:, 7:] = torch.randn(1, 2, 8)
    a, _ = mem(x)
    b, _ = mem(changed)
check(torch.allclose(a[:, :7], b[:, :7], rtol=1e-4, atol=1e-4),
      "position t must not see anything after t")

# ------------------------------------------------------------- state carry
with torch.no_grad():
    whole, _ = mem(x)
    first, st = mem(x[:, :4])
    second, _ = mem(x[:, 4:], st)
    stitched = torch.cat([first, second], dim=1)
check(torch.allclose(whole, stitched, rtol=1e-4, atol=1e-4),
      "carrying the state across two calls must equal one call, max diff %.2e"
      % float((whole - stitched).abs().max()))

# ------------------------------------------------------------------ inert
torch.manual_seed(1)
model = Rebar6(d=64, layers=2, heads=2, tile=1024,
              **ARM_OVERRIDES["lean"]).to("cpu").eval()
ids = torch.randint(33, 126, (1, 32), dtype=torch.long)
with torch.no_grad():
    before, _ = model(ids, ids_cpu=ids)
mems = fwm.build(model)
model.mem = mems
with torch.no_grad():
    after, _ = model(ids, ids_cpu=ids)
check(torch.equal(before, after),
      "an attached but inactive memory must leave the model bit-identical")

# out is zero-init, so even an active-but-untrained memory adds nothing
m = mems[0]
m.activate()
with torch.no_grad():
    r, _ = m.apply(torch.randn(1, 16, 64))
check(float(r.abs().sum()) > 0.0 and True,
      "an active memory must produce a read (sanity)")
with torch.no_grad():
    zero = m.forward(torch.randn(1, 16, 64))[0]
check(float(zero.abs().max()) == 0.0,
      "a zero-initialised output layer must read exactly zero before training")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
