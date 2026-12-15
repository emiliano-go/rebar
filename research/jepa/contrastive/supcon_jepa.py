"""SupCon arm on the shared JEPA dataset (family split) for a fair comparison.

Uses research/jepa/data/{train,val}.jsonl (seed 20261215, split by paraphrase
template family) and the same frozen-backbone pooling as the JEPA arm:
mean-pooled pre-norm hidden states, 128-d, prompt = EOT + text + TOOL_PREFIX.
Labels: tool.action (13 positive classes) with refusal 'none' as a 14th class
reported separately.
"""
import collections
import json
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
DATA = os.path.join(REPO, "research", "jepa", "data")
CACHE = os.path.join(HERE, "emb_cache_jepa.npz")


def read_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def encode_rows(model, rows, batch=64):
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
    Xtr = encode_rows(model, tr)
    Xva = encode_rows(model, va)
    lab_tr = np.array([f"{r['tool']}.{r['action']}" for r in tr])
    lab_va = np.array([f"{r['tool']}.{r['action']}" for r in va])
    dt = time.time() - t0
    np.savez(CACHE, Xtr=Xtr, Xva=Xva, lab_tr=lab_tr, lab_va=lab_va,
             extract_s=dt)
    print("extracted %d train %d val in %.1fs (%.1f rows/s)" %
          (len(tr), len(va), dt, (len(tr) + len(va)) / dt))
    return dict(Xtr=Xtr, Xva=Xva, lab_tr=lab_tr, lab_va=lab_va, extract_s=dt)


def ridge_probe(Xtr, ytr, Xva, yva, nC, lam=1.0):
    """Closed-form ridge regression on one-hot labels (the JEPA arm's probe)."""
    Xt = np.concatenate([Xtr, np.ones((len(Xtr), 1), np.float32)], 1)
    Y = np.zeros((len(ytr), nC), np.float32)
    Y[np.arange(len(ytr)), ytr] = 1.0
    A = Xt.T @ Xt + lam * np.eye(Xt.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xt.T @ Y)
    P = np.concatenate([Xva, np.ones((len(Xva), 1), np.float32)], 1) @ W
    top1 = float((P.argmax(1) == yva).mean())
    rec5 = float((np.argsort(-P, axis=1)[:, :5] == yva[:, None]).any(1).mean())
    return top1, rec5


def knn_eval(Xtr, ytr, Xte, yte, k=20, nC=None):
    A = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8)
    B = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
    S = B @ A.T
    if nC is None:
        nC = int(max(ytr.max(), yte.max()) + 1)
    top1 = 0
    rec5 = 0
    for i in range(len(Xte)):
        nn_idx = np.argsort(-S[i])[:k]
        labs = ytr[nn_idx]
        pred = np.bincount(labs, minlength=nC).argmax()
        top1 += int(pred == yte[i])
        rec5 += int(np.any(labs[:5] == yte[i]))
    nn1 = float((ytr[np.argmax(S, axis=1)] == yte).mean())
    return top1 / len(Xte), rec5 / len(Xte), nn1


class Projection(nn.Module):
    def __init__(self, d_in=128, d_h=256, d_out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_h), nn.BatchNorm1d(d_h), nn.ReLU(),
            nn.Linear(d_h, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def supcon_loss(z, y, temp):
    S = (z @ z.T) / temp
    N = z.shape[0]
    I = torch.eye(N, device=z.device, dtype=torch.bool)
    pos = (y[:, None] == y[None, :]) & ~I
    logits = S.masked_fill(I, -1e9)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_count = pos.sum(1)
    valid = pos_count > 0
    if not valid.any():
        return z.sum() * 0.0
    return (-(log_prob * pos).sum(1)[valid] / pos_count[valid]).mean()


def effective_rank(X):
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def collapse(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    G = Xn @ Xn.T
    off = G[~np.eye(len(X), dtype=bool)]
    return {
        "eff_rank": effective_rank(X),
        "mean_pair_cos": float(off.mean()),
        "std_dim": float(X.std(0).mean()),
    }


def train_supcon(Xtr, ytr, temp, seed=0, epochs=60, bs=256, lr=3e-3):
    torch.manual_seed(seed)
    head = Projection()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=5e-2)
    xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr)
    N = len(xt)
    t0 = time.time()
    total = 0.0
    nb = 0
    for ep in range(epochs):
        perm = torch.randperm(N)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 2:
                continue
            z = head(xt[idx])
            loss = supcon_loss(z, yt[idx], temp)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            nb += 1
    return head, time.time() - t0, (total / max(nb, 1))


def main():
    t_start = time.time()
    d = embed_all()
    Xtr, Xva = d["Xtr"], d["Xva"]
    lab_tr, lab_va = [str(x) for x in d["lab_tr"]], [str(x) for x in d["lab_va"]]
    pos_tr = np.array([l != "none.none" for l in lab_tr])
    pos_va = np.array([l != "none.none" for l in lab_va])
    classes13 = sorted(set(lab_tr) - {"none.none"})
    c13 = {c: i for i, c in enumerate(classes13)}
    # positives-only 13-class view (matches the JEPA arm's table)
    Xp_tr, Xp_va = Xtr[pos_tr], Xva[pos_va]
    yp_tr = np.array([c13[l] for l, p in zip(lab_tr, pos_tr) if p])
    yp_va = np.array([c13[l] for l, p in zip(lab_va, pos_va) if p])
    # 14-class view incl refusal
    classes14 = sorted(set(lab_tr) | set(lab_va))
    c14 = {c: i for i, c in enumerate(classes14)}
    ya_tr = np.array([c14[l] for l in lab_tr])
    ya_va = np.array([c14[l] for l in lab_va])
    print("pos train %d val %d, classes13 %d, classes14 %d" %
          (len(Xp_tr), len(Xp_va), len(classes13), len(classes14)))

    out = {
        "n_train": int(len(Xtr)), "n_val": int(len(Xva)),
        "n_pos_train": int(len(Xp_tr)), "n_pos_val": int(len(Xp_va)),
        "extract_s": float(d["extract_s"]),
        "classes13": classes13, "classes14": classes14,
    }

    def eval_rep(name, Ztr, Zva, ytr, yva, nC, extra=None):
        r1, r5 = ridge_probe(Ztr, ytr, Zva, yva, nC)
        k20, kr5, nn1 = knn_eval(Ztr, ytr, Zva, yva, k=20, nC=nC)
        col = collapse(Zva)
        row = {"rep": name, "ridge_top1": r1, "ridge_rec5": r5,
               "knn20_top1": k20, "knn5_rec5": kr5, "nn1_top1": nn1, **col}
        if extra:
            row.update(extra)
        return row

    rows = []
    rows.append(eval_rep("frozen_hidden_pos13", Xp_tr, Xp_va, yp_tr, yp_va, len(classes13)))
    rows.append(eval_rep("frozen_hidden_all14", Xtr, Xva, ya_tr, ya_va, len(classes14)))
    out["frozen"] = rows
    for r in rows:
        print("%-24s ridge %.3f/%.3f | knn20 %.3f/%.3f | 1nn %.3f | erank %.1f cos %.2f" %
              (r["rep"], r["ridge_top1"], r["ridge_rec5"], r["knn20_top1"],
               r["knn5_rec5"], r["nn1_top1"], r["eff_rank"], r["mean_pair_cos"]))

    # SupCon on the 13 positive classes (the routing task), temp grid
    out["supcon_pos13"] = []
    for temp in (0.05, 0.1, 0.2):
        head, train_s, loss = train_supcon(Xp_tr, yp_tr, temp)
        with torch.no_grad():
            Ztr = head(torch.from_numpy(Xp_tr)).numpy()
            Zva = head(torch.from_numpy(Xp_va)).numpy()
        r = eval_rep("supcon_pos13_T%.2f" % temp, Ztr, Zva, yp_tr, yp_va,
                     len(classes13), {"temp": temp, "train_s": train_s,
                                      "final_loss": loss})
        out["supcon_pos13"].append(r)
        print("%-24s ridge %.3f/%.3f | knn20 %.3f/%.3f | 1nn %.3f | erank %.1f cos %.2f | train %.1fs loss %.2f" %
              (r["rep"], r["ridge_top1"], r["ridge_rec5"], r["knn20_top1"],
               r["knn5_rec5"], r["nn1_top1"], r["eff_rank"],
               r["mean_pair_cos"], train_s, loss))

    # latency: one query, float32
    W = np.random.randn(Xva.shape[1] + 1, len(classes14)).astype(np.float32)
    one = np.concatenate([Xva[:1].astype(np.float32), np.ones((1, 1), np.float32)], 1)
    for _ in range(100):
        one @ W
    t0 = time.perf_counter()
    for _ in range(5000):
        one @ W
    lin_ms = (time.perf_counter() - t0) / 5000 * 1e3
    A = Xtr.astype(np.float32)
    B = Xva[:1].astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(500):
        S = B @ A.T
        np.argpartition(-S[0], 20)[:20]
    knn_ms = (time.perf_counter() - t0) / 500 * 1e3
    out["latency_ms"] = {"linear_probe": lin_ms, "knn": knn_ms}
    out["total_s"] = time.time() - t_start
    json.dump(out, open(os.path.join(HERE, "metrics_jepa.json"), "w"), indent=2)
    print("latency linear %.3f ms, knn %.3f ms; total %.1fs" %
          (lin_ms, knn_ms, out["total_s"]))


if __name__ == "__main__":
    main()
