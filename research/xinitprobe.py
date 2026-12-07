"""Probe: what does a fresh lean Rebar6 predict on code and prose windows?"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402
from textshards import PlainDataset  # noqa: E402

kw = dict(ARMS["full"])
kw.update(ARM_OVERRIDES["lean"])
torch.manual_seed(0)
model = Rebar6(d=256, layers=8, heads=8, tile=1024, **kw)
model.eval()

for root in ["/data/ornith-byte/plain/code-val", "/data/ornith-byte/plain/val-ts"]:
    ds = PlainDataset(root, seq_len=128)
    sym = np.stack([ds[i][0] for i in range(2)])
    nxt = np.stack([ds[i][2] for i in range(2)])
    print(root)
    print("  sym", sym.dtype, int(sym.min()), int(sym.max()), "nxt", int(nxt.min()), int(nxt.max()))
    print("  head", sym[0][:60].tolist())
    with torch.no_grad():
        out = model(torch.from_numpy(sym).long(), ids_cpu=torch.from_numpy(sym).long(),
                    persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    lg = lg.float()
    print("  logits shape", tuple(lg.shape), "min %.2f max %.2f std %.2f"
          % (float(lg.min()), float(lg.max()), float(lg.std())))
    ce = F.cross_entropy(lg[:, :-1].contiguous().view(-1, lg.shape[-1]),
                         torch.from_numpy(nxt).long()[:, :-1].contiguous().view(-1),
                         reduction="none")
    print("  ce mean %.3f  first 8 per-position %.2f..%.2f"
          % (float(ce.mean()), float(ce.min()), float(ce.max())))
