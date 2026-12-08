"""Verify the query-dependent read gate (Titan-Llama, 2610.19210).

A global scalar cannot say "listen here, not there", which is what a reader needs. The failure
modes that matter: the gate must start half-open (not silenced), must vary per token once trained,
must actually multiply the read, and must not break causality.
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

m = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, gate=True).eval()
with torch.no_grad():
    g = torch.sigmoid(m.gate_proj(x))
check(abs(float(g.mean()) - 0.5) < 1e-6,
      "the gate must start half-open, got mean %.4f" % float(g.mean()))
check(float(g.std()) < 1e-6, "with zero weights the gate must be constant across tokens")

# once trained the gate must vary per token
with torch.no_grad():
    m.gate_proj.weight.normal_(0, 0.5)
    g2 = torch.sigmoid(m.gate_proj(x))
check(float(g2.std()) > 1e-3,
      "a trained gate must vary across tokens, got std %.5f" % float(g2.std()))

# the gate must actually scale the read: closing it must silence the graft
m2 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, gate=True).eval()
with torch.no_grad():
    m2.out.weight.normal_(0, 0.1)
    m2.scale.fill_(1.0)
    r_open, _ = m2(x)
    # close via the BIAS, not the weight: sigmoid(-80*x) is wide open for negative x,
    # which is what my first version of this check got wrong
    m2.gate_proj.weight.zero_()
    m2.gate_proj.bias.fill_(-80.0)
    r_closed, _ = m2(x)
check(float(r_closed.abs().max()) < 1e-6,
      "closing the gate must silence the read, got %.3e" % float(r_closed.abs().max()))
check(float(r_open.abs().max()) > 1e-6, "an open gate must produce a non-zero read")

# causality
m3 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, gate=True).eval()
with torch.no_grad():
    m3.out.weight.normal_(0, 0.1); m3.scale.fill_(1.0)
    a, _ = m3(x)
    ch = x.clone(); ch[:, 40:] = torch.randn(1, 24, D)
    b, _ = m3(ch)
check(torch.allclose(a[:, :40], b[:, :40], rtol=1e-4, atol=1e-4),
      "position t must not see anything after t")

# the gate must survive normalisation: with read_norm on, gating BEFORE the LayerNorm
# would be divided straight back out and the gate would be a no-op
m4 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, gate=True,
                          read_norm=True).eval()
with torch.no_grad():
    m4.out.weight.normal_(0, 0.05)
    m4.scale.fill_(1.0)
    r_open4, _ = m4(x)
    m4.gate_proj.weight.zero_()
    m4.gate_proj.bias.fill_(-80.0)
    r_closed4, _ = m4(x)
check(float(r_closed4.abs().max()) < 1e-6,
      "the gate must silence the read even with read_norm on, got %.3e"
      % float(r_closed4.abs().max()))
check(float(r_open4.abs().max()) > 1e-6,
      "the gate must not be normalised away")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
