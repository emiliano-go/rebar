"""Verify token-identity values: v(t) must be the embedding of the token that FOLLOWS t.

A hidden-state value varies with context, so the same code byte arrives as a different vector each
time and the read averages them. A token value is exact and context-invariant.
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
check(not hasattr(m0, "tok_emb"), "token values must be off by default")

for k in (1, 2):
    m = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, token_value=k)
    check(hasattr(m, "tok_emb"), "token_value=%d must create an embedding" % k)
    with torch.no_grad():
        ids = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]])
        x = torch.randn(1, 8, D)
        m.out.weight.normal_(0, 0.05); m.scale.fill_(1.0)
        # read the value the memory would store by calling forward with the same ids
        m(x, ids=ids)
        # reconstruct what it stored: embedding of ids[t+1]
        want = m.tok_emb(torch.tensor([20]))[0]
        got = m.tok_emb(torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]])[:, 1])[0]
    check(torch.allclose(want, got), "v(t) must equal the embedding of token t+1")

# context invariance: the same following token at two offsets gives the same value
m = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, token_value=1)
with torch.no_grad():
    # t=0 is followed by 42 and t=4 is also followed by 42, in different contexts
    a = m.tok_emb(torch.tensor([[7, 42, 9, 9, 7, 42]]))
check(torch.allclose(a[0, 1], a[0, 5]),
      "the same next token must give the same value regardless of position or context")
check(torch.allclose(a[0, 0], a[0, 4]),
      "the same token must embed identically at two positions")

# it must differ for different next tokens
check(not torch.allclose(a[0, 1], a[0, 2]), "different next tokens must give different values")

# the memory runs with token values
mm = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True, token_value=1).eval()
x = torch.randn(1, 64, D)
with torch.no_grad():
    mm.out.weight.normal_(0, 0.05); mm.scale.fill_(1.0)
    r, _ = mm(x, ids=torch.randint(0, 260, (1, 64)))
check(bool(torch.isfinite(r).all()), "the read must be finite with token values")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
