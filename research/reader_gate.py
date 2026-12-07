"""Stage 2b gate: can this 3.4M byte model learn to EXTRACT a span at all?

If it cannot, half a day of SQuAD training cannot fix it and Stage 2b should be closed by evidence.
Data is generated from the KJV itself, so the answer is always a real span of the passage.

  passage  a verse
  question "Who did <subject> <verb>?"  (built from the same verse)
  target   the object's character span in the passage
"""
import re, sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import numpy as np, torch
from rebarloop_fast import load_model

dev = "cuda"
W = 256
MAXLEN = 320
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = W
if hasattr(model, "slow"):
    model.slow = None
model.use_index = False
for p in model.parameters():
    p.requires_grad_(False)

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
VERBS = "knew|slew|smote|loved|married|beguiled|shewed|took|gave|sent|brought|delivered|blessed|anointed"
PAT = re.compile(r"\b([A-Z][a-z]+)\s+(%s)\s+([A-Z][a-z]+)" % VERBS)

rows = []
for v in verses:
    m = PAT.search(v)
    if not m:
        continue
    subj, verb, obj = m.group(1), m.group(2), m.group(3)
    q = "Who did %s %s?" % (subj, verb.replace("knew", "know").replace("slew", "slay"))
    passage = v.encode("ascii", "ignore")
    seq = q.encode() + b"\n" + passage
    if len(seq) > MAXLEN - 8:
        continue
    start = len(q) + 1 + m.start(3)
    end = start + len(obj)
    if end > len(seq):
        continue
    rows.append((seq, start, end))
print("examples: %d (train %d, test %d)" % (len(rows), int(0.8*len(rows)), len(rows)-int(0.8*len(rows))), flush=True)
rng = np.random.default_rng(0); rng.shuffle(rows)
n_tr = int(0.8 * len(rows))
train, test = rows[:n_tr], rows[n_tr:]

# capture the final hidden states with a hook: the model's return tuple does not carry them
_CAP = {}
def _hook(_mod, inp, _out):
    _CAP["h"] = inp[0]
model.norm.register_forward_hook(_hook)

class Head(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = torch.nn.Linear(d, 2)
    def forward(self, h):
        return self.proj(h)          # (B,T,2) -> start/end logits

head = Head(model.d).to(dev)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)

def batch(items):
    B = len(items)
    ids = torch.zeros(B, MAXLEN, dtype=torch.long, device=dev)
    st = torch.full((B,), -1, dtype=torch.long, device=dev)
    en = torch.full((B,), -1, dtype=torch.long, device=dev)
    mask = torch.zeros(B, MAXLEN, dtype=torch.bool, device=dev)
    for i, (seq, s, e) in enumerate(items):
        a = torch.tensor([b if b < 260 else 32 for b in seq], dtype=torch.long, device=dev)
        ids[i, :a.numel()] = a
        mask[i, :a.numel()] = True
        st[i], en[i] = s, e - 1
    return ids, mask, st, en

t0 = time.perf_counter()
for step in range(1500):
    idx = rng.integers(0, len(train), 8)
    items = [train[i] for i in idx]
    ids, mask, st, en = batch(items)
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu())
    h = _CAP["h"]
    lg = head(h)
    loss = (torch.nn.functional.cross_entropy(lg[:, :, 0].masked_fill(~mask, -1e9), st)
            + torch.nn.functional.cross_entropy(lg[:, :, 1].masked_fill(~mask, -1e9), en)) / 2
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print("step %d loss %.3f (%.0fs)" % (step, float(loss.detach()), time.perf_counter() - t0), flush=True)

ok = 0
with torch.no_grad():
    for i in range(0, len(test), 16):
        items = test[i:i + 16]
        ids, mask, st, en = batch(items)
        model(ids, ids_cpu=ids.cpu())
        lg = head(_CAP["h"])
        ps = lg[:, :, 0].masked_fill(~mask, -1e9).argmax(-1)
        pe = lg[:, :, 1].masked_fill(~mask, -1e9).argmax(-1)
        for j, (seq, s, e) in enumerate(items):
            ok += (int(ps[j]) == s and int(pe[j]) == e - 1)
print("held-out exact span: %d/%d = %.3f" % (ok, len(test), ok / max(1, len(test))))
