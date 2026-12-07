"""Phase 3.3: an episode written to the engram must NOT be retrievable.

The engram has no position. But orders 2-4 are enough to memorise a short unique string if it is
trained on it, so this test asks a precise question: after the sink runs on a document containing
"the vault code is 481516" exactly once, can the organ reproduce the code?

Expected (design): NO.  If it says yes, the engram is absorbing episodes and the two-memory
separation claim is false for short strings.
"""
import sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import engram as EG
from rebarloop_fast import load_model

dev = "cuda"
T = 1024
CODE = "481516"
DOC = "the vault code is %s and the vault was sealed that night " % CODE
torch.manual_seed(0)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
for p in model.parameters():
    p.requires_grad_(False)
model.eval()

eng = EG.Engram().to(dev)
opt = torch.optim.Adam([p for p in eng.parameters() if p.requires_grad], lr=1e-3)

def window(text):
    b = text.encode()[:T]
    b = b + b" " * (T - len(b))
    return torch.tensor([[int(c) for c in b]], dtype=torch.long, device=dev)

def logits(ids):
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu())
    lg = out[0] if isinstance(out, tuple) else out
    return lg

def ask(eng, prompt, n=6):
    ids = window(prompt)
    out = []
    for _ in range(n):
        lg = eng(ids, logits(ids))
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        ids = torch.cat([ids[:, 1:], torch.tensor([[nxt]], device=dev)], 1)
    return bytes(out)

before = ask(eng, "the vault code is ")
print("BEFORE sink: %r" % before, flush=True)

# the sink: gradient on the engram only, trunk frozen, over the document containing the episode
ids = window(DOC)
for step in range(200):
    lg = eng(ids, logits(ids))[:, :-1]
    loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward(); opt.step(); opt.zero_grad()
print("sink loss %.3f" % float(loss.detach()), flush=True)

after = ask(eng, "the vault code is ")
print("AFTER  sink: %r" % after, flush=True)
print("code was %r" % CODE.encode())
print("RETRIEVED? %s" % ("YES -> engram absorbed the episode" if CODE.encode() in after else
                        "NO  -> as designed, the engram stores statistics not addresses"))
