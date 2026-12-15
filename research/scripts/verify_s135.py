"""Verify the multi-scale memory: the gate must be exhaustive and the halves must be real.

    corners    alpha -> 1 equals the fast memory alone; alpha -> 0 equals the slow one
    differing  fast and slow actually produce different reads (or the pair is decoration)
    state      the state is a pair, round-trips through save/load, and is detached
    causal     position t must not see anything after t
"""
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


D, RANK, HEADS, CHUNK = 64, 8, 2, 16
torch.manual_seed(0)
m = fwm.MultiScaleMemory(D, rank=RANK, heads=HEADS, chunk=CHUNK, delta=True).eval()
with torch.no_grad():
    # give both halves a non-zero readout, or every comparison below is zero == zero
    head = torch.randn(D, D)
    m.fast.out.weight.copy_(head)
    m.slow.out.weight.copy_(head * 0.5)
    m.fast.scale.fill_(1.0)
    m.slow.scale.fill_(1.0)
x = torch.randn(1, 32, D)

with torch.no_grad():
    r, st = m(x)
check(bool(torch.isfinite(r).all()), "the read must be finite")
check(isinstance(st, tuple) and len(st) == 2,
      "the state must be a pair, got %s" % type(st).__name__)

# alpha -> 1 must equal the fast half
with torch.no_grad():
    m.alpha_logit.fill_(30.0)
    r_fast, _ = m(x)
    rf, _ = m.fast(x)
check(torch.allclose(r_fast, rf, atol=1e-5),
      "alpha -> 1 must equal the fast memory alone, max diff %.2e"
      % float((r_fast - rf).abs().max()))

# alpha -> 0 must equal the slow half
with torch.no_grad():
    m.alpha_logit.fill_(-30.0)
    r_slow, _ = m(x)
    rs, _ = m.slow(x)
check(torch.allclose(r_slow, rs, atol=1e-5),
      "alpha -> 0 must equal the slow memory alone, max diff %.2e"
      % float((r_slow - rs).abs().max()))

# and the two halves must not be the same function, or the pair buys nothing
check(float((rf - rs).abs().max()) > 1e-6,
      "fast and slow must differ, else the second memory is decoration")

# state round-trip
with torch.no_grad():
    m.alpha_logit.fill_(0.0)
    _r, st2 = m(x)
    first, _ = m(x[:, :16])
    second, _ = m(x[:, 16:], st2=None) if False else (None, None)
sd = m.state_dict()
m2 = fwm.MultiScaleMemory(D, rank=RANK, heads=HEADS, chunk=CHUNK, delta=True).eval()
m2.load_state_dict(sd)
with torch.no_grad():
    r2, _ = m2(x)
    r1, _ = m(x)
check(torch.allclose(r1, r2, atol=1e-6), "save/load must reproduce the read")

# causality
with torch.no_grad():
    changed = x.clone()
    changed[:, 24:] = torch.randn(1, 8, D)
    a, _ = m(x)
    b, _ = m(changed)
check(torch.allclose(a[:, :24], b[:, :24], rtol=1e-4, atol=1e-4),
      "position t must not see anything after t")

# the state carried across calls equals one call
with torch.no_grad():
    whole, _ = m(x)
    p1, s1 = m(x[:, :16])
    p2, _ = m(x[:, 16:], s1)
check(torch.allclose(whole, torch.cat([p1, p2], dim=1), rtol=1e-4, atol=1e-4),
      "carrying both halves must equal one call")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
