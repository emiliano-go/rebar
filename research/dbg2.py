import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, bench_qa as Q, fwm
dev = "cuda"
doc, planted = Q.document(1 << 20, 8, 1, digits=6)
W = 16
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]
p = planted[0]; pre = p["prefix"]; T = 256
row = bytes(b" " * (T - len(pre)) + pre)
ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
m = fwm.CopyTable(128, width=W).cuda() if False else fwm.CopyTable(128, width=W)
m.to(dev).activate()
x = torch.zeros(1, T, 128, device=dev)
_r, st = m.apply(x, dict(table), ids=ids)
print("last_bias:", int(m.last_bias[0, -1]), "want", p["code"][0])
print("bits in state:", len(st))
