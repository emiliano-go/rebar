"""Measure the 6 code positions ONLY. Overall loss hid them among 235 mostly-padding targets."""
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

facts = [("Alpha","481516"), ("Bravo","739201"), ("Delta","062183"), ("Echo","554019"),
         ("Falcon","918374"), ("Gamma","207644"), ("Harbor","683120"), ("Cidar","345907")]
rows, tgts, spans = [], [], []
for name, code in facts:
    prompt = "the code for %s is " % name
    text = prompt + code + " and it is kept"
    b = text.encode(); b = b + b" "*(T-len(b))
    row = [int(c) for c in b]
    rows.append(row)
    tg = [-100]*T
    s = len(prompt)
    for i in range(len(code)):
        tg[s + i] = row[s + i]           # only the 6 code bytes
    tgts.append(tg)
ids = torch.tensor(rows, dtype=torch.long, device=dev)
targets = torch.tensor(tgts, dtype=torch.long, device=dev)

def code_acc():
    with torch.no_grad():
        lg = C.logits(model, ids)
    pred = lg[:, :-1].argmax(-1)
    gold = targets[:, 1:]
    m = gold != -100
    return float((pred[m] == gold[m]).float().mean()), float(
        torch.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]), gold.reshape(-1), ignore_index=-100))

print("before: code-byte accuracy %.3f | code-only loss %.3f" % code_acc())
for lr in (1e-4, 3e-4, 1e-3):
    bank = C.build(model, slot=0, n_spare=4, d_low=32)
    for it in range(3):
        C.consolidate(model, bank, ids, targets, steps=300, lr=lr)
        a, l = code_acc()
        print("lr %.0e after %d steps: accuracy %.3f | code loss %.3f" % (lr, (it+1)*300, a, l))
    bank.prune()
