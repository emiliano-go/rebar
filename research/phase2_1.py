"""Phase 2.1: can a fitted gate beat the hard-coded strength of 60?

For each sampled position we need three things:
  the table's candidate distribution for that cue   (what retrieval knows)
  the model's own answer with no bias               (what the fallback would give)
  the document's actual next byte                   (truth)

Then two arms decide: constant (always trust the table) and gated (trust it only when the fitted
gate says so, else fall back to the model). The gate is fitted on one half and scored on the other.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import packed_table as PT
from rebarloop_fast import FastLoop, load_model

W, T = 16, 1024
rng = np.random.default_rng(0)
doc = np.frombuffer(open("_paper/kjv.txt", "rb").read()[:1 << 20], dtype=np.uint8)
keys, vals = PT.build(bytes(doc))

# candidate distributions: how many times each next byte follows a given cue hash
cand = {}
for t in range(W - 1, doc.size - 1):
    h = int(PT._hash(doc[t - W + 1:t + 1])[0])
    cand.setdefault(h, {}).setdefault(int(doc[t + 1]), 0)
    cand[h][int(doc[t + 1])] += 1

pos = np.arange(W - 1 + T, doc.size - 2)
sample = rng.choice(pos, size=240, replace=False)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None

# ONE loop, reset per position. Building a FastLoop with use_graph=True captures a CUDA graph,
# and doing that per position cost minutes for 800 samples before a single step ran.
lp = FastLoop(model, B=1, use_graph=False)
rows = []
with torch.no_grad():
    for i, t in enumerate(sample):
        cue = bytes(doc[t - W + 1:t + 1])
        dist = cand.get(int(PT._hash(np.frombuffer(cue, dtype=np.uint8))[0]), {})
        if not dist:
            continue
        gold = int(doc[t + 1])
        ordered = sorted(dist.items(), key=lambda kv: -kv[1])
        top_byte, top_n = ordered[0]
        second = ordered[1][1] if len(ordered) > 1 else 0
        total = sum(dist.values())
        # model's own answer with no bias, on the 1024-byte context ending at this cue
        # ONE forward over the whole window: prefilling byte-by-byte via step() is 1,024
        # forwards per position and was the reason this job never finished.
        ctx = torch.tensor([[int(c) for c in doc[t - T + 1:t + 1]]], dtype=torch.long, device="cuda")
        out = model(ctx, ids_cpu=ctx.cpu())
        lg = out[0] if isinstance(out, tuple) else out
        model_byte = int(lg[0, -1].argmax())
        rows.append({
            "n": total, "top_n": top_n, "second": second, "k": len(dist),
            "margin": (top_n - second) / total,
            "top": top_byte, "gold": gold, "model": model_byte,
            "table_ok": top_byte == gold, "model_ok": model_byte == gold,
        })
        if i % 20 == 0:
            print("  scanned %d" % i, flush=True)

print("positions used: %d" % len(rows))
arr = {k: np.array([r[k] for r in rows], dtype=float) for k in ("n", "top_n", "second", "k", "margin")}
tab = np.array([r["table_ok"] for r in rows], dtype=float)
mod = np.array([r["model_ok"] for r in rows], dtype=float)
print("table-top1 accuracy %.3f | model-no-bias accuracy %.3f" % (tab.mean(), mod.mean()))

def fit_eval(X, y, Xe, ye):
    """tiny logistic regression by gradient descent: the whole gate is a handful of weights"""
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        gw = X.T @ (p - y) / len(y); gb = (p - y).mean()
        w -= 0.5 * gw; b -= 0.5 * gb
    pe = 1 / (1 + np.exp(-(Xe @ w + be))) if False else 1 / (1 + np.exp(-(Xe @ w + b)))
    return w, b, pe

FEATS = ["n", "top_n", "second", "k", "margin"]
X = np.stack([arr[f] for f in FEATS], 1)
X = (X - X.mean(0)) / (X.std(0) + 1e-9)
half = len(rows) // 2
w, b, p_held = fit_eval(X[:half], tab[:half], X[half:], tab[half:])
gate_ok = p_held > 0.5

# arms on the held-out half
tab_h, mod_h = tab[half:], mod[half:]
const_acc = tab_h.mean()
gate_acc = np.where(gate_ok, tab_h, mod_h).mean()
gate_always_model = mod_h.mean()
print("\nheld-out half (%d positions)" % len(tab_h))
print("  constant (always table)     %.3f" % const_acc)
print("  gate (table or model)       %.3f" % gate_acc)
print("  always model                %.3f" % gate_always_model)
print("  oracle (best of either)     %.3f" % np.maximum(tab_h, mod_h).mean())
print("  gate coverage of table      %.2f" % gate_ok.mean())
amb = (arr["margin"][half:] < 0.5)
if amb.sum():
    print("  ambiguous subset (n=%d): constant %.3f | gate %.3f | oracle %.3f"
          % (amb.sum(), tab_h[amb].mean(), np.where(gate_ok, tab_h, mod_h)[amb].mean(),
             np.maximum(tab_h, mod_h)[amb].mean()))
json.dump({"const": float(const_acc), "gate": float(gate_acc), "always_model": float(gate_always_model),
           "oracle": float(np.maximum(tab_h, mod_h).mean()), "n": len(tab_h),
           "weights": w.tolist(), "bias": float(b)},
          open("phase2_1_result.json", "w"), indent=1)
