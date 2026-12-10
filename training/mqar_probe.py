import sys, random, math
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/model")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
import torch, torch.nn.functional as F
from model.v6 import Rebar6

PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 800
D = int(sys.argv[3]) if len(sys.argv) > 3 else 128
dev = "cuda"
torch.manual_seed(0); rng = random.Random(0)
import os
KW = dict(levels=4, gdn2=True, use_index=False, exact_every=4, moe=True, zp=True) if os.environ.get("PLAIN")!="1" else dict(levels=4)
m = Rebar6(d=D, layers=8, **KW).to(dev)
m.window = 8192; m.win_kv = 8192; m.carry = 8192; m.tile = 512
for b in m.blocks: b.window = 8192
import os as _os
_lp=_os.environ.get("LOAD")
if _lp:
    _ck=torch.load(_lp,map_location=dev,weights_only=False); _miss,_unexp=m.load_state_dict(_ck["model"],strict=False); print("loaded",_lp,"missing",len(_miss),"unexpected",len(_unexp))
opt = torch.optim.AdamW(m.parameters(), lr=float(__import__('os').environ.get('LR','3e-4')), weight_decay=0.0)

def batch(n):
    seqs, labels = [], []
    for _ in range(n):
        pairs = [([rng.randrange(32,127) for _ in range(3)],
                  [rng.randrange(32,127) for _ in range(4)]) for _ in range(PAIRS)]
        s = [256]
        for k,v in pairs: s += k+v
        qs = [pairs[rng.randrange(PAIRS)] for _ in range(4)]
        lab = []
        for k,v in qs: s += k+v; lab += [0,0,0,-100,-100,-100,-100]
        # labels aligned to positions: predict byte at i+1 from i; mask all but query values
        full = [-100]*(len(s)-1)
        pos = 1+PAIRS*7
        for qi in range(4):
            base = pos+qi*7
            for j in range(4): full[base+2+j] = s[base+3+j]
        seqs.append(s); labels.append(full)
    L = max(len(s) for s in seqs)
    ids = torch.full((n,L), 256, dtype=torch.long)
    lab = torch.full((n,L-1), -100, dtype=torch.long)
    for i,s in enumerate(seqs):
        ids[i,:len(s)] = torch.tensor(s); lab[i,:len(s)-1] = torch.tensor(labels[i])
    return ids.to(dev), lab.to(dev)

def evaluate(n=32):
    ids, lab = batch(n)
    m.eval()
    with torch.no_grad():
        out = m(ids)
        logits = out[0] if isinstance(out, tuple) else out
    m.train()
    mask = lab >= 0
    acc = float((logits[:,:-1].argmax(-1)[mask] == lab[mask]).float().mean())
    # exact 4-byte values under teacher forcing
    pred = logits[:,:-1].argmax(-1)
    ok = tot = 0
    L = lab.shape[1]
    starts = [1+PAIRS*7+2+q*7 for q in range(4)]
    for st in starts:
        seg_ok = (pred[:, st:st+4] == lab[:, st:st+4]).all(-1)
        ok += int(seg_ok.sum()); tot += n
    return acc, ok/max(tot,1)

for step in range(1, STEPS+1):
    ids, lab = batch(32)
    out = m(ids); logits = out[0] if isinstance(out, tuple) else out
    loss = F.cross_entropy(logits[:,:-1].reshape(-1, logits.size(-1)), lab.reshape(-1), ignore_index=-100)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0 or step == 1:
        a, e = evaluate()
        print("pairs=%d d=%d step %4d loss %.3f byte-acc %.3f exact-value %.3f" % (PAIRS, D, step, float(loss), a, e), flush=True)
print("MQAR-DONE pairs=%d d=%d" % (PAIRS, D))
