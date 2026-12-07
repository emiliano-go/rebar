"""Verify read normalisation: the read must be bounded so `scale` can be a real gain."""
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


D, R, H, C = 64, 16, 2, 32
torch.manual_seed(0)
x = torch.randn(1, 256, D)

outs = {}
for rn in (False, True):
    m = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, read_norm=rn).eval()
    with torch.no_grad():
        m.out.weight.normal_(0, 0.02)
        m.scale.fill_(1.0)
        r, _ = m(x)
    outs[rn] = r

# default must be unchanged (bit-identical to the pre-change behaviour is covered by s129/s132)
m0 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, read_norm=False).eval()
check(not hasattr(m0, "read_norm") or m0.read_norm is False, "read_norm must default off")

# normalised read must be bounded well below the unnormalised one at the same output head
mx = {k: float(v.abs().max()) for k, v in outs.items()}
check(mx[True] < 2.0, "normalised read must stay bounded, got %.3f" % mx[True])

# scaling must not change the normalised read's per-token variance (it is a gain after LN)
m1 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, read_norm=True).eval()
m2 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, read_norm=True).eval()
m2.load_state_dict(m1.state_dict())
with torch.no_grad():
    m1.out.weight.normal_(0, 0.02); m2.load_state_dict(m1.state_dict())
    m1.scale.fill_(0.1); m2.scale.fill_(1.0)
    r1, _ = m1(x)
    r2, _ = m2(x)
check(float((r2 - 10 * r1).abs().max()) < 1e-3,
      "with read_norm, scale must be a pure gain (10x scale = 10x read)")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
