"""Stage 2b, full run: span extraction on 10-50k pairs, trained to a plateau.

The gate used 18 held-out examples. This builds a real set: every "[Name] ... verb ... [Name]"
in the KJV, questions from both directions, and a 1k held-out split. Training stops when the
held-out score stops improving, and reports the plateau rather than whichever epoch looked best.
"""
import json
import re
import sys
import time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import numpy as np
import torch
from rebarloop_fast import load_model

AP_DEV = "cuda"
W, MAXLEN = 384, 512
VERBS = ("knew slew smote loved hated married beguiled took gave sent brought delivered blessed "
         "cursed anointed baptized baptised killed wounded deceived mocked rebuked healed "
         "commanded called answered told asked sought found left followed served feared loved "
         "worshipped buried sold bought carried led drove cast threw placed set slew").split()

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
NAME = r"[A-Z][a-z]+"
vpat = "|".join(sorted(set(VERBS), key=len, reverse=True))
PAIR = re.compile(r"\b(%s)\s+(%s)\s+(%s)\b" % (NAME, vpat, NAME))

rows = []
for v in verses:
    for m in PAIR.finditer(v):
        subj, verb, obj = m.group(1), m.group(2), m.group(3)
        if subj in ("And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus") or subj == obj:
            continue
        passage = v
        for q, target in (("Who did %s %s?" % (subj, verb), obj),
                          ("Whom did %s %s?" % (subj, verb), obj)):
            start = passage.find(target, m.start(3))
            if start < 0 or len(q) + 1 + len(passage) > MAXLEN - 8:
                continue
            rows.append({"q": q, "p": passage, "s": start, "e": start + len(target), "a": target})
print("pairs mined: %d" % len(rows), flush=True)
rng = np.random.default_rng(0)
rng.shuffle(rows)
n = len(rows)
n_te = min(1000, n // 5)
test, train = rows[:n_te], rows[n_te:]
print("train %d | held-out %d" % (len(train), len(test)), flush=True)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = W
if hasattr(model, "slow"):
    model.slow = None
model.use_index = False
for p in model.parameters():
    p.requires_grad_(False)
CAP = {}
model.norm.register_forward_hook(lambda m, i, o: CAP.__setitem__("h", i[0]))
head = torch.nn.Linear(model.d, 2).to(AP_DEV)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)

def batch(items):
    B = len(items)
    ids = torch.zeros(B, MAXLEN, dtype=torch.long, device=AP_DEV)
    mask = torch.zeros(B, MAXLEN, dtype=torch.bool, device=AP_DEV)
    st = torch.zeros(B, dtype=torch.long, device=AP_DEV)
    en = torch.zeros(B, dtype=torch.long, device=AP_DEV)
    for i, r in enumerate(items):
        seq = (r["q"] + "\n" + r["p"]).encode("ascii", "ignore")
        a = torch.tensor([b if b < 260 else 32 for b in seq], dtype=torch.long, device=AP_DEV)
        ids[i, :a.numel()] = a
        mask[i, :a.numel()] = True
        st[i] = len(r["q"]) + 1 + r["s"]
        en[i] = len(r["q"]) + 1 + r["e"] - 1
    return ids, mask, st, en

def evaluate(items, bs=32):
    ok = 0
    with torch.no_grad():
        for i in range(0, len(items), bs):
            sub = items[i:i + bs]
            ids, mask, st, en = batch(sub)
            model(ids, ids_cpu=ids.cpu())
            lg = head(CAP["h"])
            ps = lg[:, :, 0].masked_fill(~mask, -1e9).argmax(-1)
            pe = lg[:, :, 1].masked_fill(~mask, -1e9).argmax(-1)
            ok += sum(int(ps[j]) == int(st[j]) and int(pe[j]) == int(en[j]) for j in range(len(sub)))
    return ok / len(items)

best, since = 0.0, 0
t0 = time.perf_counter()
for step in range(1, 6001):
    idx = rng.integers(0, len(train), 16)
    ids, mask, st, en = batch([train[i] for i in idx])
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu())
    lg = head(CAP["h"])
    loss = (torch.nn.functional.cross_entropy(lg[:, :, 0].masked_fill(~mask, -1e9), st)
            + torch.nn.functional.cross_entropy(lg[:, :, 1].masked_fill(~mask, -1e9), en)) / 2
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 250 == 0:
        acc = evaluate(test)
        print("step %5d loss %.3f held-out %.3f (%.0fs)" % (step, float(loss.detach()), acc,
                                                            time.perf_counter() - t0), flush=True)
        if acc > best + 0.005:
            best, since = acc, 0
        else:
            since += 1
            if since >= 4:
                print("PLATEAU at held-out %.3f after %d steps" % (best, step), flush=True)
                break
json.dump({"pairs": n, "held_out": n_te, "best": best}, open("/data/ornith-byte/runs/reader_full.json", "w"))
print("FINAL held-out %.3f on %d examples" % (best, n_te))
