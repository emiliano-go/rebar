"""Verify the short causal convolution on the memory input (2609.16183)."""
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
x = torch.randn(1, 48, D)

# default must be unchanged: kernel 0 adds no parameters and no effect
m0 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, conv_kernel=0).eval()
check(not hasattr(m0, "in_conv"), "kernel 0 must not create a convolution")

m4 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, conv_kernel=4).eval()
# the readout is zero-initialised, so ANY change inside the organ is invisible in its output.
# Give both copies a non-zero readout or every comparison below is zero == zero (the same
# vacuous-assertion trap that bit verify_s135).
head = torch.randn(D, D)
for mm in (m0, m4):
    with torch.no_grad():
        mm.out.weight.copy_(head)
        mm.scale.fill_(1.0)
with torch.no_grad():
    a, _ = m0(x)
    b, _ = m4(x)
check(not torch.allclose(a, b), "kernel 4 must change the output")

# depthwise: parameters scale with dims, not dims^2
n_conv = sum(p.numel() for n, p in m4.named_parameters() if n.startswith("in_conv"))
check(n_conv == D * 4 + D, "conv must be depthwise, got %d parameters" % n_conv)

# causality
with torch.no_grad():
    ch = x.clone(); ch[:, 30:] = torch.randn(1, 18, D)
    c, _ = m4(ch)
check(torch.allclose(b[:, :30], c[:, :30], rtol=1e-5, atol=1e-5),
      "position t must not see anything after t")

# receptive field of the CONVOLUTION itself. Testing it through the whole memory is
# invalid: the memory is recurrent, so perturbing position 26 changes the state and
# legitimately affects position 30 through S, not through the conv.
with torch.no_grad():
    z = torch.randn(1, D, 48)
    base = m4.in_conv(z)[:, :, :48]
    z3 = z.clone(); z3[:, :, 27] += 5.0
    z4 = z.clone(); z4[:, :, 26] += 5.0
    r3 = m4.in_conv(z3)[:, :, :48]
    r4 = m4.in_conv(z4)[:, :, :48]
check(float((r3[:, :, 30] - base[:, :, 30]).abs().max()) > 1e-5,
      "the conv at t must see t-k+1 (t-3 for kernel 4)")
check(float((r4[:, :, 30] - base[:, :, 30]).abs().max()) < 1e-5,
      "the conv at t must NOT see t-k (t-4 for kernel 4)")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
