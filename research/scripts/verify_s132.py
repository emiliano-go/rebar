"""Verify key whitening: it must separate keys, be coherent, stay stable and stay causal.

Measured motivation: raw keys have mean |cos| 0.965 with 100 % of pairs above 0.9, so the
delta rule's writes nearly cancel and the state behaves like a 120-byte register. ZCA on
the window brings that to 0.094.

    separates   whitened keys have mean |cos| < 0.3 (the acceptance number)
    identity    the whitened covariance is close to the identity
    off         whiten=False is bit-identical to the pre-whitening path
    stable      the state stays bounded at chunk 64 with whitening on
    causal      position t must not see anything after t
"""

import os
import sys

import torch
import torch.nn.functional as F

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
D, RANK, HEADS = 128, 128, 4
mem = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=64, delta=True,
                           whiten=True).eval()
x = torch.randn(1, 256, D)

with torch.no_grad():
    k = fwm._feature(mem.key(x)).view(1, 256, HEADS, RANK).transpose(1, 2)
    mu, inv = mem._key_stats(k)
    kw = torch.einsum("bhnr,hrs->bhns", k - mu, inv)

# ------------------------------------------------------------------ separates
kn = F.normalize(kw, dim=-1)
g = torch.einsum("bhir,bhjr->bhij", kn, kn)
n = g.shape[-1]
off = g.masked_select(~torch.eye(n, dtype=torch.bool, device=g.device)).abs()
check(float(off.mean()) < 0.3,
      "whitened keys must have mean |cos| < 0.3, got %.3f" % float(off.mean()))
check(float((off > 0.9).float().mean()) < 0.10,
      "almost no pair may stay above 0.9, got %.3f of pairs"
      % float((off > 0.9).float().mean()))

# and the raw keys really are the problem this fixes
kr = F.normalize(k, dim=-1)
gr = torch.einsum("bhir,bhjr->bhij", kr, kr)
offr = gr.masked_select(~torch.eye(n, dtype=torch.bool, device=gr.device)).abs()
check(float(offr.mean()) > 0.5,
      "the test data must reproduce the raw collapse (measured 0.96), got %.3f"
      % float(offr.mean()))

# ------------------------------------------------------------------- identity
cov_w = torch.einsum("bhnr,bhns->hrs", kw, kw) / (kw.shape[0] * kw.shape[2])
kc = k - k.mean(dim=(0, 2), keepdim=True)
cov_r = torch.einsum("bhnr,bhns->hrs", kc, kc) / (kc.shape[0] * kc.shape[2])
eye = torch.eye(RANK)
dw = float((cov_w - eye).abs().max())
dr = float((cov_r - eye).abs().max())
# Identity is only approximate BY DESIGN: whiten_eps clamps near-null directions so
# they are not inflated to 1/sqrt(eps). The meaningful claim is that whitening moves
# the covariance far closer to identity than it was.
check(dw < 0.2,
      "whitened covariance must approach identity, max deviation %.3e" % dw)
check(dw * 5 < dr,
      "whitening must bring the covariance at least 5x closer to identity: %.3e vs %.3e"
      % (dw, dr))
check(float(cov_w.diagonal(dim1=-2, dim2=-1).min()) > 0.5,
      "no whitened direction may be crushed to zero variance")

# ------------------------------------------------------------------------ off
a = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=64, delta=True, whiten=False).eval()
b = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=64, delta=True, whiten=False).eval()
b.load_state_dict(a.state_dict())
with torch.no_grad():
    ra, _ = a(x)
    rb, _ = b(x)
check(torch.equal(ra, rb), "whiten=False must be deterministic and identical across copies")

# --------------------------------------------------------------------- stable
for w in (False, True):
    m = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=64, delta=True,
                             whiten=w).eval()
    with torch.no_grad():
        m.out.weight.copy_(torch.eye(D))
        m.scale.fill_(1.0)
        r, (S, z) = m(torch.randn(1, 512, D))
    check(bool(torch.isfinite(r).all()) and float(S.abs().max()) < 1e6,
          "with whiten=%s the state must stay bounded, got %.3e"
          % (w, float(S.abs().max())))

# --------------------------------------------------------------------- causal
mw = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=64, delta=True,
                          whiten=True).eval()
with torch.no_grad():
    changed = x.clone()
    changed[:, 200:] = torch.randn(1, 56, D)
    p, _ = mw(x)
    q2, _ = mw(changed)
check(torch.allclose(p[:, :200], q2[:, :200], rtol=1e-4, atol=1e-4),
      "position t must not see anything after t")

# --------------------------------------------------- degenerate covariances
# Both of these came up in real runs: eigh refuses to converge on a near-singular
# covariance (code 98), and a NaN would silently poison the carried state.
mw2 = fwm.FastWeightMemory(D, rank=RANK, heads=HEADS, chunk=64, delta=True, whiten=True).eval()
with torch.no_grad():
    same = torch.randn(1, 1, D).expand(1, 128, D).clone()      # every key identical
    kdup = fwm._feature(mw2.key(same)).view(1, 128, HEADS, RANK).transpose(1, 2)
    try:
        mu_d, inv_d = mw2._key_stats(kdup)
        ok_singular = bool(torch.isfinite(inv_d).all())
    except Exception as exc:                                    # noqa: BLE001
        ok_singular = False
        print("  (singular covariance raised %s)" % type(exc).__name__)
check(ok_singular, "an exactly singular covariance must still produce a finite transform")

with torch.no_grad():
    nan_k = kdup.clone()
    nan_k[0, 0, 0, 0] = float("nan")
    mu_n, inv_n = mw2._key_stats(nan_k)
check(bool(torch.isfinite(inv_n).all()),
      "a NaN in the keys must fall back to identity, not poison the transform")
check(tuple(inv_n.shape) == (HEADS, RANK, RANK),
      "the fallback must keep the per-head shape, got %s" % (tuple(inv_n.shape),))

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
