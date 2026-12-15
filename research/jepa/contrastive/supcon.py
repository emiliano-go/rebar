"""Supervised contrastive arm for the Rebar JEPA comparison.

Frozen 3M byte decoder (models/rebar-intent-v3d.pt) -> mean-pooled hidden
states at the pre-norm layer of the served prompt (EOT + text + TOOL_PREFIX).
Labels are tool+action (14 classes incl. refusal 'none').

Outputs: embeddings cache, metrics json, and a human summary on stdout.
Run: taskset -c 10 .venv/bin/python research/jepa/contrastive/supcon.py
"""
import collections
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "training"))
import train_intent as T  # noqa: E402

torch.set_num_threads(1)
CKPT = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
DATA = "/data/ornith-byte/intent"
CACHE = os.path.join(HERE, "emb_cache.npz")


def label_of(t):
    if t == "none":
        return "none"
    if t.startswith("add ") and t.endswith("to my shopping list"):
        return "shopping.create"
    if t == "what is on my shopping list":
        return "shopping.query"
    if t.startswith("mark ") and t.endswith("as bought"):
        return "shopping.edit"
    if t.startswith("remove ") and t.endswith("from my shopping list"):
        return "shopping.delete"
    if t.startswith("i spent "):
        return "expenses.create"
    if t.startswith("how much did i spend"):
        return "expenses.query"
    if t.startswith("schedule a meeting"):
        return "meetings.create"
    if t == "what meetings do i have":
        return "meetings.query"
    if t.startswith("log my ") and "dose" in t:
        return "meds.create"
    if t == "what meds did i take":
        return "meds.query"
    if t.startswith("add ") and t.endswith("to my reading list"):
        return "books.create"
    if t == "what books am i reading":
        return "books.query"
    if t.startswith("remember that my "):
        return "facts.create"
    return "other"


def read_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def encode_rows(model, rows, batch=64):
    """Return (N, d) mean-pooled pre-norm hidden states."""
    prompts = [[T.EOT] + list(bytes(r["text"], "utf-8")) + list(T.TOOL_PREFIX)
               for r in rows]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = np.zeros((len(rows), 128), dtype=np.float32)
    cap = {}

    def hook(mod, inp):
        cap["h"] = inp[0].detach()

    handle = model.norm.register_forward_pre_hook(hook)
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            L = max(len(prompts[i]) for i in idx)
            ids = torch.zeros((len(idx), L), dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.float32)
            for b, i in enumerate(idx):
                p = prompts[i]
                ids[b, :len(p)] = torch.tensor(p)
                mask[b, :len(p)] = 1.0
            with torch.no_grad():
                model(ids, ids_cpu=ids)
            h = cap["h"]
            pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            for b, i in enumerate(idx):
                out[i] = pooled[b].numpy()
    finally:
        handle.remove()
    return out


def embed_all(force=False):
    if os.path.exists(CACHE) and not force:
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    model, ck, kw, pidx = T.load_model(CKPT, "cpu", use_index=False)
    model.eval()
    tr = read_rows(os.path.join(DATA, "train.jsonl"))
    va = read_rows(os.path.join(DATA, "val.jsonl"))
    # label every row; rows the taxonomy does not cover are dropped
    tr = [r for r in tr if label_of(r["target"]) != "other"]
    va = [r for r in va if label_of(r["target"]) != "other"]
    # stratified subsample of train so extraction fits the timebox
    rng = np.random.RandomState(1234)
    by = collections.defaultdict(list)
    for i, r in enumerate(tr):
        by[label_of(r["target"])].append(i)
    keep = []
    for lab, ids in by.items():
        k = min(len(ids), 800)
        keep.extend(rng.choice(ids, k, replace=False).tolist())
    keep.sort()
    tr_s = [tr[i] for i in keep]
    tr_n, va_n = len(tr_s), len(va)
    Xtr = encode_rows(model, tr_s)
    Xva = encode_rows(model, va)
    ytr = np.array([label_of(r["target"]) for r in tr_s])
    yva = np.array([label_of(r["target"]) for r in va])
    classes = sorted(set(ytr) | set(yva))
    cmap = {c: i for i, c in enumerate(classes)}
    ytr = np.array([cmap[y] for y in ytr], dtype=np.int64)
    yva = np.array([cmap[y] for y in yva], dtype=np.int64)
    dt = time.time() - t0
    np.savez(CACHE, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva,
             classes=np.array(classes), extract_s=dt)
    print("extracted train %d val %d in %.1fs (%.1f rows/s)" %
          (tr_n, va_n, dt, (tr_n + va_n) / dt))
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva,
                classes=np.array(classes), extract_s=np.array(dt))


def knn_eval(Xtr, ytr, Xte, yte, k=20):
    # cosine similarity
    A = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8)
    B = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
    S = B @ A.T
    nC = int(max(ytr.max(), yte.max()) + 1)
    top1 = 0
    rec5 = 0
    for i in range(len(Xte)):
        nn_idx = np.argsort(-S[i])[:k]
        labs = ytr[nn_idx]
        pred = np.bincount(labs, minlength=nC).argmax()
        top1 += int(pred == yte[i])
        # recall@k: a true-class neighbour among the top k
        rec5 += int(np.any(labs[:5] == yte[i]))
    return top1 / len(Xte), rec5 / len(Xte)


def train_linear(Xtr, ytr, Xva, yva, seed=0, epochs=300, lr=0.02, wd=1e-4):
    torch.manual_seed(seed)
    nC = int(max(ytr.max(), yva.max()) + 1)
    W = nn.Linear(Xtr.shape[1], nC)
    nn.init.zeros_(W.bias)
    opt = torch.optim.AdamW(W.parameters(), lr=lr, weight_decay=wd)
    xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr)
    t0 = time.time()
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        opt.zero_grad()
        loss = loss_fn(W(xt), yt)
        loss.backward()
        opt.step()
    dt = time.time() - t0
    with torch.no_grad():
        logits = W(torch.from_numpy(Xva))
        pred = logits.argmax(1).numpy()
        top1 = float((pred == yva).mean())
        p = torch.softmax(logits, 1)
        rec5 = float((p.topk(5, dim=1).indices.numpy() == yva[:, None]).any(1).mean())
    return top1, rec5, dt


class Projection(nn.Module):
    def __init__(self, d_in=128, d_h=256, d_out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_h), nn.ReLU(), nn.Linear(d_h, d_out))

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=1)


def supcon_loss(z, y, temp):
    z = F.normalize(z, dim=1)
    S = (z @ z.T) / temp
    N = z.shape[0]
    I = torch.eye(N, device=z.device, dtype=torch.bool)
    # positives: same label, excluding self
    pos = (y[:, None] == y[None, :]) & ~I
    logits = S.masked_fill(I, -1e9)
    # denominator per row: all others
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_count = pos.sum(1)
    valid = pos_count > 0
    loss = -(log_prob * pos).sum(1)[valid] / pos_count[valid]
    return loss.mean()


def effective_rank(X):
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def collapse_metrics(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    G = Xn @ Xn.T
    off = G[~np.eye(len(X), dtype=bool)]
    return {
        "eff_rank": effective_rank(X),
        "mean_pair_cos": float(off.mean()),
        "std_dim": float(X.std(0).mean()),
    }


def train_supcon(Xtr, ytr, Xva, yva, temp, seed=0, epochs=60, bs=512, lr=3e-3):
    torch.manual_seed(seed)
    nC = int(max(ytr.max(), yva.max()) + 1)
    head = Projection()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr)
    N = len(xt)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(N)
        total = 0.0
        nb = 0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 2:
                continue
            z = head(xt[idx])
            loss = supcon_loss(z, yt[idx], temp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            nb += 1
    train_s = time.time() - t0
    with torch.no_grad():
        Ztr = head(xt).numpy()
        Zva = head(torch.from_numpy(Xva)).numpy()
    # linear probe on the learned representation (train linear on Ztr)
    lin_top1, lin_rec5, lin_s = train_linear(Ztr, ytr, Zva, yva)
    knn_top1, knn_rec5 = knn_eval(Ztr, ytr, Zva, yva)
    return {
        "temp": temp, "train_s": train_s, "final_loss": total / max(nb, 1),
        "head_lin_top1": lin_top1, "head_lin_rec5": lin_rec5,
        "head_knn20_top1": knn_top1, "head_knn5_rec5": knn_rec5,
        "head_rank": effective_rank(Ztr),
        "head_mean_cos": collapse_metrics(Ztr)["mean_pair_cos"],
        "lin_probe_s": lin_s,
        "Ztr": Ztr, "Zva": Zva,
    }


def main():
    t_start = time.time()
    d = embed_all()
    Xtr, ytr, Xva, yva, classes = d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["classes"]
    print("classes", len(classes), list(classes))
    print("shapes", Xtr.shape, Xva.shape)
    # raw frozen hidden states as reference
    raw_lin_top1, raw_lin_rec5, probe_s = train_linear(Xtr, ytr, Xva, yva)
    raw_knn_top1, raw_knn_rec5 = knn_eval(Xtr, ytr, Xva, yva)
    raw_collapse = collapse_metrics(Xtr)
    # per-query latency: linear probe float32 matvec on CPU
    W = np.random.randn(Xva.shape[1], len(classes)).astype(np.float32)
    one = Xva[:1].astype(np.float32)
    # warm up
    for _ in range(50):
        _ = one @ W
    t0 = time.perf_counter()
    for _ in range(2000):
        _ = one @ W
    lin_lat_ms = (time.perf_counter() - t0) / 2000 * 1e3
    # kNN search latency for one query against train embeddings (numpy)
    A = Xtr.astype(np.float32)
    B = Xva[:1].astype(np.float32)
    for _ in range(20):
        _ = B @ A.T
    t0 = time.perf_counter()
    for _ in range(200):
        S = B @ A.T
        _ = np.argpartition(-S[0], 20)[:20]
    knn_lat_ms = (time.perf_counter() - t0) / 200 * 1e3
    print("RAW  lin top1 %.4f rec5 %.4f | knn top1 %.4f rec5 %.4f | rank %.1f mean_cos %.3f | probe %.4fs | lin_lat %.3fms knn_lat %.3fms" %
          (raw_lin_top1, raw_lin_rec5, raw_knn_top1, raw_knn_rec5,
           raw_collapse["eff_rank"], raw_collapse["mean_pair_cos"],
           probe_s, lin_lat_ms, knn_lat_ms))
    results = {
        "raw": {
            "lin_top1": raw_lin_top1, "lin_rec5": raw_lin_rec5,
            "knn20_top1": raw_knn_top1, "knn5_rec5": raw_knn_rec5,
            **raw_collapse,
            "linear_train_s": probe_s,
        },
        "latency_ms": {"linear_probe": lin_lat_ms, "knn": knn_lat_ms},
        "n_train": int(len(ytr)), "n_val": int(len(yva)),
        "classes": [str(c) for c in classes],
        "extract_s": float(d["extract_s"]),
        "supcon": [],
    }
    for temp in (0.05, 0.1, 0.2):
        r = train_supcon(Xtr, ytr, Xva, yva, temp)
        results["supcon"].append({k: v for k, v in r.items() if not k.startswith("Z")})
        print("SUPCON temp %.2f: train %.1fs loss %.3f | lin top1 %.4f rec5 %.4f | knn top1 %.4f rec5 %.4f | rank %.1f mean_cos %.3f" %
              (temp, r["train_s"], r["final_loss"], r["head_lin_top1"],
               r["head_lin_rec5"], r["head_knn20_top1"], r["head_knn5_rec5"],
               r["head_rank"], r["head_mean_cos"]))
    # best temp by head linear top1, collapse metrics on its val embeddings
    best = max(results["supcon"], key=lambda x: (x["head_lin_top1"], x["head_knn20_top1"]))
    results["best_temp"] = best["temp"]
    results["total_s"] = time.time() - t_start
    json.dump(results, open(os.path.join(HERE, "metrics.json"), "w"), indent=2)
    print("BEST temp", best["temp"], "total %.1fs" % results["total_s"])


if __name__ == "__main__":
    main()
