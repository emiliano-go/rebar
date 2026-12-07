"""Did the bank learn to RECALL, or to COPY from context? The 5.5 failure needs a cause."""
import sys
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import consolidate as C
from rebarloop_fast import load_model

dev="cuda"; T=256
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
if hasattr(model,"slow"): model.slow=None
model.eval()

prompt, code = "the code for Alpha is ", "481516"
text = prompt + code + " and it is kept"
b = text.encode(); b = b + b" "*(T-len(b))
row = [int(c) for c in b]
ids = torch.tensor([row], dtype=torch.long, device=dev)
tg = list(row); tg[:len(prompt)-1] = [-100]*(len(prompt)-1)
targets = torch.tensor([tg], dtype=torch.long, device=dev)

bank = C.build(model, slot=0, n_spare=4, d_low=32)
C.consolidate(model, bank, ids, targets, steps=400, lr=3e-3)

def gen(prefix, n=6):
    cur = torch.tensor([[int(c) for c in prefix.encode()]], dtype=torch.long, device=dev)
    out=[]
    for _ in range(n):
        with torch.no_grad():
            lg = C.logits(model, cur)
        nx = int(lg[0,-1].argmax()); out.append(nx)
        cur = torch.cat([cur[:,1:], torch.tensor([[nx]], device=dev)],1)
    return bytes(out)

print("RECALL  (code not in context):", gen(prompt), "want", code.encode())
copy_ctx = prompt + code + ". the code for Alpha is "
print("COPY    (code in context)    :", gen(copy_ctx), "want", code.encode())
