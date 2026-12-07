import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, fwm
from rebarloop_fast import load_model
dev="cuda"; T,W=1024,16
text = open("_paper/kjv.txt","rb").read()
text = bytes(b if b<128 else 32 for b in text)
table = {}
for t in range(W-1, len(text)-1):
    table[text[t-W+1:t+1]] = text[t+1]
s = 5000
cue = text[s:s+24]; want = text[s+24:s+54]
print("cue  :", cue)
print("want :", want)
print("window in table:", cue[-W:] in table, "->", table.get(cue[-W:], b"?"))
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=W, copy_strength=60.0)
for m in mem: m.deactivate()
mem[-1].activate()
row = bytes(b" "*(T-len(cue)) + cue)
ids = torch.tensor([[b if b<260 else 32 for b in row]], dtype=torch.long, device=dev)
st = {"mem":[None]*(len(model.blocks)-1)+[table]}
with torch.no_grad():
    out = model(ids, ids_cpu=ids.cpu(), state=st)
lg = out[0] if isinstance(out, tuple) else out
print("last_bias:", int(mem[-1].last_bias[0,-1]), " argmax:", int(lg[0,-1].argmax()), " want byte:", want[0])
print("mem attached?", hasattr(model,"mem"), "active:", mem[-1]._active)
