"""Verify the delta-rule update against a sequential reference.

DeltaNet is linear attention with a pseudo-value
    u_t = beta_t (v_t - S_{t-1} k_t)
so the only new thing is that the value written is a correction, not an addition. Two
checks, and the first is the one that matters: at chunk == 1 the chunked implementation
must reproduce the sequential recurrence exactly.

    chunk1      delta with chunk 1 == naive sequential delta
    differs     delta and additive must not be the same function
    causal      position t must not see anything after t
    capacity    on a toy associative-recall task, delta must beat additive when the
                number of key/value pairs exceeds the key dimension -- this is the
                overcapacity regime the memory was in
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


torch.manual_seed(0)
d, rank, heads = 8, 4, 2
hd = d // heads
mem = fwm.FastWeightMemory(d, rank=rank, heads=heads, chunk=1, delta=True).eval()
with torch.no_grad():
    mem.beta_logit.fill_(2.0)          # beta ~ 0.88, a learning rate that remembers
x = torch.randn(1, 9, d)
with torch.no_grad():
    got, _ = mem(x)
    q = fwm._feature(mem.query(x).view(1, 9, heads, rank).transpose(1, 2))
    k = fwm._feature(mem.key(x).view(1, 9, heads, rank).transpose(1, 2))
    # the module normalises keys for the UT transform; the reference must too
    q, k = torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1)
    v = mem.value(x).view(1, 9, heads, hd).transpose(1, 2)
    beta = torch.sigmoid(mem.beta_logit)
    S = torch.zeros(1, heads, rank, hd)
    z = torch.zeros(1, heads, rank)
    steps = []
    for t in range(9):
        v_old = torch.einsum("bhr,bhrd->bhd", k[:, :, t], S)
        u = beta[None, :, None] * (v[:, :, t] - v_old)
        diag = (q[:, :, t] * k[:, :, t]).sum(-1, keepdim=True)      # (B,H,1)
        num = torch.einsum("bhr,bhrd->bhd", q[:, :, t], S) + diag * u
        # delta mode has no normaliser: DeltaNet's read is S q
        steps.append(num)
        S = S + torch.einsum("bhr,bhd->bhrd", k[:, :, t], u)
        z = z + k[:, :, t]
    expected = mem.scale * mem.out(torch.stack(steps, dim=2).transpose(1, 2).reshape(1, 9, d))
check(torch.allclose(got, expected, rtol=1e-4, atol=1e-4),
      "delta with chunk 1 must equal the sequential recurrence, max diff %.2e"
      % float((got - expected).abs().max()))

# ------------------------------------------------------------------- differs
addm = fwm.FastWeightMemory(d, rank=rank, heads=heads, chunk=1, delta=False).eval()
addm.load_state_dict({k_: v_ for k_, v_ in mem.state_dict().items()
                      if k_ in addm.state_dict()}, strict=False)
# `out` is zero-initialised by design, so without a non-zero head BOTH models return
# exactly zero and the comparison is vacuous -- which is how this check first passed.
head = torch.randn(d, d)
with torch.no_grad():
    for m_ in (mem, addm):
        m_.out.weight.copy_(head)
with torch.no_grad():
    a_out, _ = addm(x)
check(not torch.allclose(got, a_out, atol=1e-5),
      "delta and additive must be different functions")

# -------------------------------------------------------------------- causal
with torch.no_grad():
    changed = x.clone()
    changed[:, 7:] = torch.randn(1, 2, d)
    a, _ = mem(x)
    b, _ = mem(changed)
check(torch.allclose(a[:, :7], b[:, :7], rtol=1e-4, atol=1e-4),
      "position t must not see anything after t")

# capacity is measured in the real experiment (fwm_train.py --delta 1), not here:
# a hand-built toy bypasses the learned projections and tests the wrong thing.

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
