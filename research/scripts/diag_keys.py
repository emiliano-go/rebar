"""How parallel are the keys the memory writes? The number that explains the 120-byte ceiling."""
import sys
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
import fwm
from rebarloop_fast import load_model

dev = "cuda"
m = load_model("/data/ornith-byte/runs/copy_w2048.pt")
corpus = Q.corpus(1 << 20)
ids = torch.tensor([[b if b < 260 else 32 for b in corpus[:1024]]],
                   dtype=torch.long, device=dev)
with torch.no_grad():
    x = m.emb(ids)

for whiten in (False, True):
    mem = fwm.FastWeightMemory(128, rank=128, heads=4, chunk=64,
                               delta=True, whiten=whiten).to(dev).eval()
    with torch.no_grad():
        # eval mode: whitening uses its stored identity statistics, so warm the EMA first
        mem.train()
        mem._ = mem(m.forward.__self__ and x) if False else None
        mem.eval()
        k = fwm._feature(mem.key(x)).view(1, 1024, 4, 128).transpose(1, 2)
        if whiten:
            mu, inv = mem._key_stats(k, update=False)
            k = torch.einsum("bhnr,hrs->bhns", k - mu, inv)
        k = torch.nn.functional.normalize(k, dim=-1)
        g = torch.einsum("bhir,bhjr->bhij", k, k)
        n = g.shape[-1]
        off = g.masked_select(~torch.eye(n, dtype=torch.bool, device=g.device)).abs()
        print("whiten=%-5s mean|cos|=%.4f  frac>0.9=%.4f  frac>0.99=%.4f"
              % (whiten, float(off.mean()),
                 float((off > 0.9).float().mean()),
                 float((off > 0.99).float().mean())))
