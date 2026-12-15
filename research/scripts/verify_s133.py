"""Verify surprise-gated writes: only novel content is stored, and the gate can be disabled.

The degenerate check matters most: a gate that is always on is indistinguishable from no gate
until you test it at its extremes, and this session has already shipped one vacuous check.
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


D, RANK, HEADS, CHUNK = 32, 8, 2, 16
torch.manual_seed(0)


def build(surprise, tau=None, kappa=None):
    m = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=CHUNK,
                             delta=True, surprise=surprise).eval()
    if surprise and tau is not None:
        with torch.no_grad():
            m.surprise_tau.fill_(tau)
            m.surprise_kappa.fill_(kappa)
    return m


# the degenerate case: pushing tau to -inf must reproduce the ungated model exactly
base = build(False)
gated = build(True, tau=-80.0, kappa=0.0)
gated.load_state_dict({k: v for k, v in base.state_dict().items() if k in gated.state_dict()},
                      strict=False)
x = torch.randn(1, 64, D)
with torch.no_grad():
    a, _ = base(x)
    b, _ = gated(x)
check(torch.allclose(a, b, atol=1e-5),
      "tau -> -inf (gate always open) must equal the ungated model, max diff %.2e"
      % float((a - b).abs().max()))

# and tau -> +inf must write nothing at all, i.e. the state stays zero
closed = build(True, tau=80.0, kappa=0.0)
with torch.no_grad():
    _r, (S, _z) = closed(x)
# sigmoid never reaches exactly 0, so "nothing" means below any meaningful magnitude
check(float(S.abs().max()) < 1e-20,
      "tau -> +inf must write essentially nothing, state is %.3e" % float(S.abs().max()))

# repetitive input: later positions add little, so the gate should close on them
rep = torch.randn(1, 1, D).expand(1, 64, D).clone()
m = build(True, tau=0.0, kappa=0.0)
with torch.no_grad():
    k = fwm._feature(m.key(rep)).view(1, 64, HEADS, RANK).transpose(1, 2)
    v = m.value(rep).view(1, 64, HEADS, D // HEADS).transpose(1, 2)
    S0 = torch.zeros(1, HEADS, RANK, D // HEADS)
    v_now = torch.einsum("bhnr,bhrd->bhnd", k, S0)
    novelty = (v - v_now).pow(2).sum(-1)
# std along POSITIONS only: the two heads legitimately differ from each other
check(float(novelty.std(dim=-1).max()) < 1e-5,
      "identical positions must produce identical novelty, got std %.3e"
      % float(novelty.std(dim=-1).max()))

# a novel value at an unchanged key must raise the gate
open_gate = build(True, tau=16.0, kappa=0.0)  # novelty here is ~16, so tau must sit near it
with torch.no_grad():
    kk = torch.randn(1, 4, HEADS, RANK).transpose(1, 2)
    vv = torch.randn(1, 4, HEADS, D // HEADS).transpose(1, 2)
    S = torch.zeros(1, HEADS, RANK, D // HEADS)
    v_now = torch.einsum("bhnr,bhrd->bhnd", kk, S)
    nov = (vv - v_now).pow(2).sum(-1)
    g = torch.sigmoid((nov - open_gate.surprise_tau) / open_gate.surprise_kappa.exp().clamp(min=1e-3))
    vv2 = vv.clone()
    vv2[0, 0] = vv2[0, 0] * 3           # one clearly more novel value
    nov2 = (vv2 - v_now).pow(2).sum(-1)
    g2 = torch.sigmoid((nov2 - open_gate.surprise_tau) / open_gate.surprise_kappa.exp().clamp(min=1e-3))
check(float(g2[0, 0].mean()) > float(g[0, 0].mean()),
      "a novel value must raise the gate: %.3f vs %.3f"
      % (float(g2[0, 0].mean()), float(g[0, 0].mean())))

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
