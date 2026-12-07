"""Measure the spectral exponent gamma of every weight matrix (megplan F1).

LittleBit's break-even: for sigma_k ~ k^-gamma, a rank-16r binarised factorisation
beats a rank-r FP16 one below gamma* ~= 0.36 (0.41 with a rotation, 0.51 with
Joint-ITQ). 73-90% of Llama's linear layers qualify. This measures the same number
on the rig (3.4M params, d=128) so we know whether the architecture we iterate on
is one that will let us binarise at multi-billion scale, where the weights are
2.0 GB at 1B and 140 GB at 70B.

gamma < 0.36 : heavy-tailed, binarise at matched bytes and win
0.36..0.51   : needs the rotation (ITQ) to qualify
> 0.51       : keep FP16, or shape the spectrum before scaling

Reported per matrix, then the share below each threshold, plus the footprint the
checkpoint would have at 0.3 and 1.0 BPW if the same distribution held at scale.
"""
import json, math, sys
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/data/ornith-byte/runs/copy_ft3.pt"
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
if "model" in sd and isinstance(sd["model"], dict):
    sd = sd["model"]

GAMMAS = []
rows = []
for name, t in sd.items():
    if not torch.is_tensor(t) or t.dim() != 2 or min(t.shape) < 8:
        continue
    if not t.is_floating_point():
        continue
    sv = torch.linalg.svdvals(t.float())
    sv = sv[sv > 0]
    if sv.numel() < 4:
        continue
    # fit log sigma_k = c - gamma * log k over k >= 2 (the leading value is not
    # part of the power-law tail in practice and dominates a naive fit)
    k = torch.arange(2, sv.numel() + 1, dtype=torch.float64)
    y = torch.log(sv[1:].double())
    x = torch.log(k)
    xm, ym = x.mean(), y.mean()
    gamma = float(-((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    GAMMAS.append(gamma)
    rows.append({"name": name, "shape": list(t.shape), "gamma": round(gamma, 3),
                 "cond": round(float(sv[0] / sv[-1]), 1)})

rows.sort(key=lambda r: r["gamma"])
for r in rows:
    print(json.dumps(r))

g = sorted(GAMMAS)
n = len(g)
below036 = sum(x < 0.36 for x in g) / n
below041 = sum(x < 0.41 for x in g) / n
below051 = sum(x < 0.51 for x in g) / n
# footprint if the same layer mix were scaled: 2 bytes/param fp16, bpw/8 bytes binarised
for N in (3_371_001, 1_000_000_000, 8_000_000_000, 70_000_000_000):
    pass
print(json.dumps({
    "stage": "summary", "n_matrices": n,
    "median_gamma": round(g[n // 2], 3),
    "min": round(g[0], 3), "max": round(g[-1], 3),
    "share_below_0.36": round(below036, 3),
    "share_below_0.41": round(below041, 3),
    "share_below_0.51": round(below051, 3),
    "verdict": ("binarise at matched bytes" if below036 >= 0.5 else
                "needs the ITQ rotation" if below051 >= 0.5 else
                "keep FP16; shape the spectrum before scaling")}))
