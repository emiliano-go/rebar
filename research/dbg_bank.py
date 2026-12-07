import sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import consolidate as C
from rebarloop_fast import load_model

dev="cuda"; T=256
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
if hasattr(model,"slow"): model.slow=None
model.eval()

prompt = "the code for Alpha is "
code = "481516"
text = prompt + code + " and it is kept"
b = text.encode(); b = b + b" "*(T-len(b))
row = [int(c) for c in b]
ids = torch.tensor([row], dtype=torch.long, device=dev)
tg = list(row); tg[:len(prompt)] = [-100]*len(prompt)
targets = torch.tensor([tg], dtype=torch.long, device=dev)

bank = C.build(model, slot=0, n_spare=4, d_low=32)
def tf_pred():
    with torch.no_grad():
        lg = C.logits(model, ids)
    p = lg[0, len(prompt)-1].argmax().item()
    return chr(p), p

print("untrained teacher-forced first digit:", tf_pred(), "want", code[0])
loss = C.consolidate(model, bank, ids, targets, steps=400, lr=3e-3)
print("loss %.4f" % loss)
print("trained  teacher-forced first digit:", tf_pred(), "want", code[0])

def gen(n=6):
    cur = torch.tensor([[int(c) for c in prompt.encode()]], dtype=torch.long, device=dev)
    out=[]
    for _ in range(n):
        with torch.no_grad():
            lg = C.logits(model, cur)
        nx = int(lg[0,-1].argmax()); out.append(nx)
        cur = torch.cat([cur[:,1:], torch.tensor([[nx]], device=dev)],1)
    return bytes(out)
print("generated:", gen(), "want", code.encode())
bank.prune()
print("after prune generated:", gen())
