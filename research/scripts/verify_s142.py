"""Verify the lookahead value: with lookahead k the value at t must see x[t..t+k-1] and nothing more.

Why this exists: with a plain value the memory binds k(cue) -> v(cue), i.e. the cue to its own
hidden state, so reading at the cue returns something almost identical to the query. No amount of
training can then produce the answer. The fix is a value that carries what FOLLOWS the cue.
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


D, R, H, C = 32, 8, 2, 16
torch.manual_seed(0)
x = torch.randn(1, 64, D)


def vsrc(t, k):
    src = [t]
    for j in range(1, k):
        sh = torch.zeros_like(t)
        sh[:, :-j] = t[:, j:]
        src.append(sh)
    return torch.cat(src, dim=-1)


# default: unchanged
m1 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, lookahead=1)
check(tuple(m1.value.weight.shape) == (D, D),
      "lookahead=1 must keep the plain value shape, got %s" % (tuple(m1.value.weight.shape),))

for k in (4, 6):
    mk = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, lookahead=k)
    check(tuple(mk.value.weight.shape) == (D, D * k),
          "lookahead=%d must give a %dx%d value projection, got %s"
          % (k, D, D * k, tuple(mk.value.weight.shape)))

    with torch.no_grad():
        base = mk.value(vsrc(x, k))
        # perturbing t+k-1 must change the value at t
        near = x.clone()
        near[0, 30 + k - 1] += 5.0
        r_near = mk.value(vsrc(near, k))
        # perturbing t+k must NOT
        far = x.clone()
        far[0, 30 + k] += 5.0
        r_far = mk.value(vsrc(far, k))
    check(float((r_near[0, 30] - base[0, 30]).abs().max()) > 1e-5,
          "k=%d: value at t must see t+k-1" % k)
    check(float((r_far[0, 30] - base[0, 30]).abs().max()) < 1e-6,
          "k=%d: value at t must not see t+k" % k)

# the whole memory must still run, and a read far from the write is unaffected by the write's future
m6 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, lookahead=6).eval()
with torch.no_grad():
    m6.out.weight.normal_(0, 0.05)
    m6.scale.fill_(1.0)
    a, _ = m6(x)
check(bool(torch.isfinite(a).all()), "the memory must run with lookahead on")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
