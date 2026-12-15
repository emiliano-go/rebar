"""JEPA arm (agent 5): invariance + SIGReg on frozen 3M decoder features.

Tiny CPU experiment: frozen decoder mean-pooled hidden states (128-d), a
trained projection MLP (128->256->128), LeJEPA-style objective: MSE between
mean-centered views + SIGReg (sliced Epps-Pulley normality test), optional
supervised tool/action CE. Loop: no clip vs clip, JW14-style. Eval: linear
probe top-1, recall@k pair retrieval, 1-NN routing, collapse (var, erank).
"""
import json, os, sys, time, collections
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "training"))
import train_intent as T

DATA = os.path.join(REPO, "research/jepa/data")
CKPT = os.path.join(REPO, "models/rebar-intent-v3d.pt")
CACHE = os.path.join(HERE, "emb_cache.npz")
torch.manual_seed(1234); np.random.seed(1234)

def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

def encode_texts(texts):
    """Mean-pooled pre-norm hidden states of the frozen decoder (as supcon)."""
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        d = {str(k): v for k, v in zip(z["keys"], z["vals"])}
        if all(t in d for t in texts):
            return d
    model, ck, kw, pidx = T.load_model(CKPT, "cpu", use_index=False)
    model.eval()
    prompts = [[T.EOT] + list(bytes(t, "utf-8")) + list(T.TOOL_PREFIX) for t in texts]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = np.zeros((len(texts), 128), dtype=np.float32)
    cap = {}
    def hook(mod, inp):
        cap["h"] = inp[0].detach()
    handle = model.norm.register_forward_pre_hook(hook)
    try:
        for s in range(0, len(order), 64):
            idx = order[s:s + 64]
            L = max(len(prompts[i]) for i in idx)
            ids = torch.zeros((len(idx), L), dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.float32)
            for b, i in enumerate(idx):
                p = prompts[i]; ids[b, :len(p)] = torch.tensor(p); mask[b, :len(p)] = 1.0
            with torch.no_grad():
                model(ids, ids_cpu=ids)
            h = cap["h"]
            pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            for b, i in enumerate(idx):
                out[i] = pooled[b].numpy()
    finally:
        handle.remove()
    d = {t: out[i] for i, t in enumerate(texts)}
    prior_keys, prior_vals = [], []
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        prior_keys = [str(k) for k in z["keys"]]; prior_vals = [v for v in z["vals"]]
    keys = prior_keys + [t for t in texts if t not in set(prior_keys)]
    seen = {}
    for k, v in zip(prior_keys, prior_vals): seen[k] = v
    for t in texts: seen[t] = d[t]
    np.savez(CACHE, keys=np.array(list(seen.keys()), dtype=object),
             vals=np.stack([seen[k] for k in seen.keys()]))
    return d

# ---- data ---------------------------------------------------------------
tr = read(os.path.join(DATA, "train.jsonl"))
va = read(os.path.join(DATA, "val.jsonl"))
pairs_tr = [p for p in read(os.path.join(DATA, "pairs_train.jsonl")) if p["relation"] == "same_operation"]
pairs_va = [p for p in read(os.path.join(DATA, "pairs_val.jsonl")) if p["relation"] == "same_operation"]
print("rows train %d val %d  same_operation pairs train %d val %d" % (len(tr), len(va), len(pairs_tr), len(pairs_va)))

# label = tool.action, excluding refusal rows (intent != positive)
def lab(r):
    return "%s.%s" % (r["tool"], r["action"])
tr = [r for r in tr if r.get("intent") == "positive"]
va = [r for r in va if r.get("intent") == "positive"]
classes = sorted({lab(r) for r in tr} | {lab(r) for r in va})
cmap = {c: i for i, c in enumerate(classes)}
print("classes", len(classes), classes)

# keep encode volume bounded: sample train rows, keep all val
rng = np.random.RandomState(1234)
if len(tr) > 2400:
    keep = rng.choice(len(tr), 2400, replace=False)
    tr = [tr[i] for i in sorted(keep)]
if len(pairs_tr) > 1800:
    keep = rng.choice(len(pairs_tr), 1800, replace=False)
    pairs_tr = [pairs_tr[i] for i in sorted(keep)]

all_texts = list({r["text"] for r in tr} | {r["text"] for r in va} |
                 {p["text_a"] for p in pairs_tr + pairs_va} | {p["text_b"] for p in pairs_tr + pairs_va})
t0 = time.time()
feat = encode_texts(all_texts)
enc_s = time.time() - t0
Xtr = np.stack([feat[r["text"]] for r in tr])
Xva = np.stack([feat[r["text"]] for r in va])
ytr = np.array([cmap[lab(r)] for r in tr], dtype=np.int64)
yva = np.array([cmap[lab(r)] for r in va], dtype=np.int64)
Xtr = torch.tensor(Xtr); Xva = torch.tensor(Xva)
ytr_t = torch.tensor(ytr); yva_t = torch.tensor(yva)
Pa = torch.tensor(np.stack([feat[p["text_a"]] for p in pairs_tr]))
Pb = torch.tensor(np.stack([feat[p["text_b"]] for p in pairs_tr]))
print("encoded %d texts in %.1fs (%.0f/s)" % (len(all_texts), enc_s, len(all_texts) / max(enc_s, 1e-6)))

# ---- baselines ----------------------------------------------------------
def hashed_features(texts, dim=512):
    """Char 2-4-gram signed hashing, L2-normalised dense router features."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        t = t.lower()
        for n in (2, 3, 4):
            for j in range(len(t) - n + 1):
                g = t[j:j + n]
                h = hash(g) & 0x7fffffff
                out[i, h % dim] += 1.0 if (h >> 16) & 1 else -1.0
        norm = np.linalg.norm(out[i])
        if norm > 0: out[i] /= norm
    return out

def ridge_probe(X, y, Xv, yv, lam=1e-2):
    X = np.asarray(X, dtype=np.float64); Xv = np.asarray(Xv, dtype=np.float64)
    mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-6
    Xn = (X - mu) / sd; Xvn = (Xv - mu) / sd
    Y = np.eye(int(max(y.max(), yv.max())) + 1)[y]
    W = np.linalg.solve(Xn.T @ Xn + lam * np.eye(X.shape[1]), Xn.T @ Y)
    return float((np.argmax(Xvn @ W, 1) == yv).mean())

def knn_acc(X, y, Xv, yv, k=1):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    Xv = Xv / (np.linalg.norm(Xv, axis=1, keepdims=True) + 1e-8)
    S = Xv @ X.T
    idx = np.argsort(-S, axis=1)[:, :k]
    preds = y[idx]
    if k == 1:
        return float((preds[:, 0] == yv).mean())
    out = []
    for r in range(len(yv)):
        c = collections.Counter(preds[r].tolist()).most_common(1)[0][0]
        out.append(c == yv[r])
    return float(np.mean(out))

def recall_at_k(Xa, Xb, k=(1, 5, 10)):
    A = Xa / (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-8)
    B = Xb / (np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-8)
    S = A @ B.T
    res = {}
    for kk in k:
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        res["R@%d" % kk] = float(np.mean([(idx[i] == i).any() for i in range(len(A))]))
    return res

R = {}
tr_txt = [r["text"] for r in tr]; tr_lbl = [lab(r) for r in tr]
va_txt = [r["text"] for r in va]; va_lbl = [lab(r) for r in va]
Htr = hashed_features(tr_txt); Hva = hashed_features(va_txt)
R["hashed_ngram_router_acc"] = ridge_probe(Htr, ytr, Hva, yva)
R["hashed_ngram_1nn"] = knn_acc(Htr, ytr, Hva, yva)
R["linear_probe_frozen_acc"] = ridge_probe(Xtr.numpy(), ytr, Xva.numpy(), yva)
R["frozen_1nn_acc"] = knn_acc(Xtr.numpy(), ytr, Xva.numpy(), yva)
print("baselines:", {k: round(v, 4) for k, v in R.items()})

# ---- JEPA training ------------------------------------------------------
class Head(nn.Module):
    def __init__(self, din=128, d=128, ncls=14):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                 nn.Linear(256, d))
        self.cls = nn.Linear(d, ncls)
    def forward(self, x):
        z = self.net(x)
        return z, self.cls(z)

U = torch.randn(128, 256)
U = U / U.norm(dim=0, keepdim=True)
TGRID = torch.linspace(0.2, 3.5, 17)
WT = torch.exp(-0.5 * TGRID ** 2)

def sigreg(z, n_proj=256):
    """Sliced Epps-Pulley: compare empirical CF of random projections to N(0,1)."""
    zc = z - z.mean(0, keepdim=True)
    u = U[:, :n_proj]
    x = zc @ u                      # B x M
    x = x / (x.std(0, keepdim=True) + 1e-6)  # standardize projection, as LeJEPA does
    ph = torch.cos(x.unsqueeze(-1) * TGRID)  # B x M x T
    ecf = ph.mean(0)
    target = torch.exp(-0.5 * TGRID ** 2)
    return ((ecf - target).pow(2) * WT).mean()

def collapse_stats(z):
    z = z - z.mean(0, keepdim=True)
    var = z.var(0).mean().item()
    cov = (z.T @ z) / max(len(z) - 1, 1)
    ev = torch.linalg.eigvalsh(cov).clamp(min=0)
    p = ev / (ev.sum() + 1e-12)
    erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    return var, erank

def train_run(use_sup, use_clip, use_sigreg=True, lam=1.0, steps=60, bs=256, lr=3e-3):
    torch.manual_seed(1234)
    head = Head(din=128, d=128, ncls=len(classes))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    t0 = time.time()
    P = len(Pa)
    losses = []
    for step in range(steps):
        idx = torch.randint(0, P, (bs,))
        za, ca = head(Pa[idx])
        zb, cb = head(Pb[idx])
        zm = torch.cat([za, zb], 0)
        zc = zm - zm.mean(0, keepdim=True)
        zca, zcb = zc[:bs], zc[bs:]
        inv = (zca - zcb).pow(2).mean()
        loss = inv
        if use_sigreg:
            loss = loss + lam * sigreg(zm)
        if use_sup:
            # supervised label loss on the pair texts: the (same) op label of the pair
            li = torch.randint(0, len(Xtr), (bs,))
            zs, ls = head(Xtr[li])
            loss = loss + F.cross_entropy(ls, ytr_t[li])
        opt.zero_grad()
        loss.backward()
        if use_clip:
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
    dt = time.time() - t0
    head.eval()
    with torch.no_grad():
        ztr, _ = head(Xtr); zva, lva = head(Xva)
        ztr_n = ztr.numpy(); zva_n = zva.numpy()
        var, erank = collapse_stats(torch.cat([za, zb], 0))
        out = {
            "steps": steps, "batch": bs, "train_s": round(dt, 2),
            "train_ms_per_step": round(1000 * dt / steps, 1),
            "final_loss": round(float(losses[-1]), 4),
            "first_loss": round(float(losses[0]), 4),
            "var": round(var, 3), "erank": round(erank, 1),
            "classes": len(classes),
            "probe_acc": ridge_probe(ztr_n, ytr, zva_n, yva),
            "head_cls_acc": float((lva.argmax(1) == yva_t).float().mean()),
            "1nn_acc": knn_acc(ztr_n, ytr, zva_n, yva),
            "recall": recall_at_k(ztr_n, zva_n),
        }
        # pair retrieval on held-out val pairs
        Pva = torch.tensor(np.stack([feat[p["text_a"]] for p in pairs_va]))
        Qva = torch.tensor(np.stack([feat[p["text_b"]] for p in pairs_va]))
        with torch.no_grad():
            za_v, _ = head(Pva); zb_v, _ = head(Qva)
        out["val_pair_recall"] = recall_at_k(za_v.numpy(), zb_v.numpy(), k=(1, 5))
        return out, head

runs = {}
for name, sup, clip, sig in [
    ("unsup_nosig_noclip", False, False, False),
    ("unsup_nosig_clip", False, True, False),
    ("unsup_sig_noclip", False, False, True),
    ("unsup_sig_clip", False, True, True),
    ("sup_sig_noclip", True, False, True),
    ("sup_sig_clip", True, True, True),
]:
    out, head = train_run(sup, clip, sig)
    runs[name] = out
    print(name, json.dumps(out))

# supervised contrastive baseline: left to agent 6 (script exists at
# research/jepa/contrastive/supcon.py but had produced no results by our end)
out = {"baselines": R, "runs": runs, "encode_s": enc_s,
       "n_train": len(tr), "n_val": len(va), "n_pair_train": len(pairs_tr), "n_pair_val": len(pairs_va)}
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print("saved", os.path.join(HERE, "results.json"))
