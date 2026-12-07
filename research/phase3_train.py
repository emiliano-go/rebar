"""Phase 3.1: baseline vs trained engram on digit and spelling accuracy, copy table OFF."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import engram as EG
from rebarloop_fast import load_model

dev = "cuda"
T = 1024
NBYTES = 400_000
torch.manual_seed(0); rng = np.random.default_rng(0)

import sys as _s
if len(_s.argv) > 1 and _s.argv[1] == "digits":
    # the KJV contains no digits at all (0 lines), so metric (a) needs a corpus that has them
    import bench_qa as _Q
    _doc, _ = _Q.document(NBYTES, 24, 1, digits=6)
    text = bytes(b if b < 128 else 32 for b in _doc)
    print("corpus: bench_qa document with digits", flush=True)
else:
    raw = open("_paper/kjv.txt", "rb").read()
    text = bytes(b if b < 128 else 32 for b in raw[:NBYTES])
    print("corpus: KJV", flush=True)
arr = np.frombuffer(text, dtype=np.uint8)
n_win = arr.size // T
print("windows: %d (%d bytes)" % (n_win, n_win * T), flush=True)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
for p in model.parameters():
    p.requires_grad_(False)
model.eval()

# cache trunk logits (fp16) once: the engram trains against a frozen backbone
ids_all, log_all = [], []
with torch.no_grad():
    for w in range(n_win):
        seg = torch.tensor([[int(c) for c in arr[w * T:(w + 1) * T]]], dtype=torch.long, device=dev)
        out = model(seg, ids_cpu=seg.cpu())
        lg = out[0] if isinstance(out, tuple) else out
        ids_all.append(seg.cpu()); log_all.append(lg[0].to(torch.float16).cpu())
        if w % 50 == 0:
            print("  cached %d/%d" % (w, n_win), flush=True)
ids_all = torch.cat(ids_all, 0).reshape(-1)          # flat positions
log_all = torch.cat(log_all, 0)                      # (N, vocab), flat
print("cached logits:", tuple(log_all.shape), flush=True)

# hash the whole corpus once; training and eval both index into this
idx = {}
_flat = ids_all[None]
for order in EG.ORDERS:
    idx[order] = EG.Engram.keys(_flat, order)[0]
# collision diagnostic: distinct contexts vs buckets
for order in EG.ORDERS:
    distinct = torch.unique(idx[order]).numel()
    print("order %d: %d distinct buckets used of %d" % (order, distinct, EG.BUCKETS), flush=True)

split = int(0.85 * n_win)
tr = slice(0, split * T - 1)
te = slice(split * T, n_win * T - 1)

def evaluate(eng, use_engram=True):
    """chunked, flat. use_engram=False is the TRUE control: trunk logits alone.

    The first run of this script always applied the engram, so its "baseline" was the trunk plus an
    untrained random projection - not the trunk. That contaminated every before/after comparison.
    """
    eng.eval()
    with torch.no_grad():
        out = []
        for lo, hi in ((0, split * T), (split * T, n_win * T)):
            d_ok = d_n = a_ok = a_n = ok = cnt = 0
            for c0 in range(lo, hi - 2048, 2048):
                ids = ids_all[c0:c0 + 2048].to(dev)[None]
                base = log_all[c0:c0 + 2048].to(dev).float()[None]
                lg = (eng(ids, base) if use_engram else base)[0, :-1]
                pred = lg.argmax(-1)
                gold = ids[0, 1:]
                good = (pred == gold)
                dm, am = EG.digit_mask(gold), EG.alpha_mask(gold)
                d_ok += int(good[dm].sum()); d_n += int(dm.sum())
                a_ok += int(good[am].sum()); a_n += int(am.sum())
                ok += int(good.sum()); cnt += good.numel()
            out.append((d_ok / max(1, d_n), a_ok / max(1, a_n), ok / max(1, cnt), d_n))
        return out

eng = EG.Engram().to(dev)
params = [p for p in eng.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=1e-3)
print("engram params: %.2f M" % (sum(p.numel() for p in params) / 1e6), flush=True)

base_m = evaluate(eng, use_engram=False)
print("TRUNK-ONLY train: digit %.4f | alpha %.4f | all %.4f | n_digit %d"
      % (base_m[0][0], base_m[0][1], base_m[0][2], base_m[0][3]), flush=True)
print("TRUNK-ONLY held-out: digit %.4f | alpha %.4f | all %.4f | n_digit %d"
      % (base_m[1][0], base_m[1][1], base_m[1][2], base_m[1][3]), flush=True)

B = 8
for ep in range(3):
    eng.train()
    limit = split * T
    starts = rng.integers(0, limit - T - 1, size=400)
    tot, cnt = 0.0, 0
    for i in range(0, len(starts) - B + 1, B):
        ids = torch.stack([ids_all[s0:s0 + T] for s0 in starts[i:i + B]]).to(dev)
        base = torch.stack([log_all[s0:s0 + T].to(dev).float() for s0 in starts[i:i + B]])
        lg = eng(ids, base)[:, :-1]
        gold = ids[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), gold.reshape(-1))
        loss.backward(); opt.step(); opt.zero_grad()
        tot += float(loss.detach()); cnt += 1
        if i % 200 == 0:
            print("  ep%d step %d loss %.3f" % (ep, i, tot / max(1, cnt)), flush=True)
    print("epoch %d mean loss %.3f" % (ep, tot / max(1, cnt)), flush=True)

m = evaluate(eng)
print("TRAINED   train: digit %.4f | alpha %.4f | all %.4f" % (m[0][0], m[0][1], m[0][2]), flush=True)
print("TRAINED   held-out: digit %.4f | alpha %.4f | all %.4f" % (m[1][0], m[1][1], m[1][2]), flush=True)
json.dump({"base_train": base_m[0][:3], "base_test": base_m[1][:3],
           "trained_train": m[0][:3], "trained_test": m[1][:3]},
          open("phase3_result_%s.json" % ("digits" if len(_s.argv) > 1 else "kjv"), "w"), indent=1)
torch.save(eng.state_dict(), "engram_3_1_%s.pt" % ("digits" if len(_s.argv) > 1 else "kjv"))
