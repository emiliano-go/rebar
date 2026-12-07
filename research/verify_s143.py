"""Verify byte-window keys: the same bytes must give the same key, whatever surrounds them.

This is the fix for the measured failure that a hidden-state key could not recognise its own cue
(mean |cos| 0.09 between the two occurrences). A byte key is context-free by construction.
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

m0 = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True)
check(not hasattr(m0, "byte_key"), "byte keys must be off by default")

W = 16
m = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, byte_key_width=W)
cue = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133, 144, 155, 166, 177])
ids = torch.cat([cue, torch.full((16,), 200), cue])[None]
k = m._byte_window_key(ids)

# 1. same bytes, different surroundings -> identical key
check(torch.allclose(k[:, :, W - 1], k[:, :, W + 16 + W - 1], atol=1e-6),
      "the same 16 bytes must produce the same key at two offsets")

# 2. and the cosine is exactly 1 after normalisation
n = torch.nn.functional.normalize(k, dim=-1)
g = torch.einsum("bhir,bhjr->bhij", n, n)[0, 0]
check(abs(float(g[W - 1, W + 16 + W - 1]) - 1.0) < 1e-4,
      "cos(same cue, two offsets) must be 1.0, got %.4f" % float(g[W - 1, W + 16 + W - 1]))

# 3. different bytes -> different key (the key must still be discriminative)
check(not torch.allclose(k[:, :, 5], k[:, :, 25]),
      "different byte windows must give different keys")

# 4. the window really is W long: changing a byte W positions back must not affect t
with torch.no_grad():
    alt = ids.clone()
    alt[0, W + 16 + W - 1 - W] = 7          # exactly W before the second cue's last byte
    k2 = m._byte_window_key(alt)
check(torch.allclose(k[:, :, W + 16 + W - 1], k2[:, :, W + 16 + W - 1], atol=1e-6),
      "a byte W positions back must not enter the window")

# 5. and one W-1 back must
with torch.no_grad():
    alt2 = ids.clone()
    alt2[0, W + 16 + W - 1 - (W - 1)] = 7
    k3 = m._byte_window_key(alt2)
check(not torch.allclose(k[:, :, W + 16 + W - 1], k3[:, :, W + 16 + W - 1]),
      "a byte W-1 positions back must enter the window")

# 6. the memory runs with byte keys and is finite
mm = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, byte_key_width=W).eval()
x = torch.randn(1, 64, D)
with torch.no_grad():
    mm.out.weight.normal_(0, 0.05); mm.scale.fill_(1.0)
    r, _ = mm(x, ids=torch.randint(0, 260, (1, 64)))
check(bool(torch.isfinite(r).all()), "the read must be finite with byte keys")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
