"""Isolation test for the table-state organ: does it return the FAINT or the EXACT entry?"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
import fwm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--window", type=int, default=16)
ap.add_argument("--filler", type=int, default=400)
ap.add_argument("--cap", type=int, default=2048)
ap.add_argument("--bias", type=float, default=0.0)
a = ap.parse_args()

D, V = 64, 260

cs, os_ = [], []
for s in range(a.n):
    torch.manual_seed(7000 + s)
    m = fwm.TableMemory(D, rank=64, heads=4, cap=a.cap, byte_key_width=a.window,
                        lookahead=2, distant_bias=a.bias).eval()
    with torch.no_grad():
        m.out.weight.copy_(torch.eye(D)); m.scale.fill_(1.0)
        cue = torch.randint(1, V, (1, a.window))
        code = torch.randint(1, V, (1, 8))
        filler = torch.randint(1, V, (1, a.filler))
        ids = torch.cat([cue, code, filler, cue], dim=1)
        x = torch.randn(1, ids.shape[1], D)
        r, _ = m(x, ids=ids)
        want = m._value(x[:, a.window - 1:a.window])[:, :, 0].reshape(1, -1)
        other = m._value(x[:, a.window + 4:a.window + 5])[:, :, 0].reshape(1, -1)
        got = r[0, -1].reshape(1, -1)
        cs.append(float(torch.nn.functional.cosine_similarity(got, want, dim=1)))
        os_.append(float(torch.nn.functional.cosine_similarity(got, other, dim=1)))
cs = torch.tensor(cs); os_ = torch.tensor(os_)
g = cs - os_
print("table window=%d filler=%d cap=%d bias=%.1f | cos(ans)=%.3f+-%.3f cos(other)=%.3f gap=%+.3f+-%.3f (z=%.1f)"
      % (a.window, a.filler, a.cap, a.bias,
         float(cs.mean()), float(cs.std() / a.n ** 0.5), float(os_.mean()),
         float(g.mean()), float(g.std() / a.n ** 0.5),
         float(g.mean() / max(1e-9, g.std() / a.n ** 0.5))))
