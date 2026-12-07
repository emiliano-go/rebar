import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, bench_qa as Q, fwm
from rebarloop_fast import load_model
dev = "cuda"
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=16)
for m in mem:
    m.deactivate()
mem[-1].activate()
doc, planted = Q.document(1 << 20, 8, 1, digits=6)
W = 16
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]
p = planted[0]
pre = p["prefix"]
T = 256
row = bytes(b" " * (T - len(pre)) + pre)
print("last 16 bytes of row:", row[-16:])
print("in table:", row[-16:] in table, "-> expected", table.get(row[-16:], b"?"))
ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
st = {"mem": [None] * (len(model.blocks) - 1) + [table]}
with torch.no_grad():
    out = model(ids, ids_cpu=ids.cpu(), state=st)
lg = out[0] if isinstance(out, tuple) else out
print("last_bias:", None if mem[-1].last_bias is None else int(mem[-1].last_bias[0, -1]))
print("argmax at last position:", int(lg[0, -1].argmax()), "want", p["code"][0])
