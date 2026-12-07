import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, fwm
from rebarloop_fast import load_model
dev="cuda"; T,W=1024,16
text = open("_paper/kjv.txt","rb").read()
text = bytes(b if b<128 else 32 for b in text)
table = {}
for t in range(W-1, len(text)-1):
    table[text[t-W+1:t+1]] = text[t+1]
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=W, copy_strength=60.0)
for m in mem: m.deactivate()
mem[-1].activate()
starts = [i for i in range(200, len(text)-200, 7919)][:50]
ok6 = ok1 = 0
t0=time.perf_counter()
for s in starts:
    cue, want = text[s:s+24], text[s+24:s+30]
    row = bytes(b" "*(T-len(cue)) + cue)
    ids = torch.tensor([[b if b<260 else 32 for b in row]], dtype=torch.long, device=dev)
    got = bytearray()
    for k in range(6):
        st = {"mem":[None]*(len(model.blocks)-1)+[dict(table)]}
        with torch.no_grad():
            out = model(ids, ids_cpu=ids.cpu(), state=st)
        lg = out[0] if isinstance(out, tuple) else out
        nxt = int(lg[0,-1].argmax()); got.append(nxt)
        row = row[-T+1:] + bytes([nxt])
        ids = torch.tensor([[b if b<260 else 32 for b in row]], dtype=torch.long, device=dev)
    ok6 += (bytes(got)==want); ok1 += (got[0]==want[0])
dt=time.perf_counter()-t0
print("Bible, 24-byte cue, 6-byte answer: exact %d/%d = %.2f | first byte %d/%d = %.2f | %.0f ms/answer"
      % (ok6, len(starts), ok6/len(starts), ok1, len(starts), ok1/len(starts), 1000*dt/len(starts)))
print("prediction from per-byte ambiguity (94%% agree): 6 bytes -> %.2f" % (0.94**6))
