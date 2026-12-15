"""Arm E1: representation and head variants for the semantic routing pilot.

Builds the same fit set as the hardened trainer (train split + 281 train-side
polarity hard negatives), extracts several candidate representations in one
model pass, and scores each candidate with the same protocol:

  * thresholds (tau, margin_tau) selected on TRAIN-only grouped 5-fold CV over
    template_family, mirroring the runtime leading-polarity screen;
  * val read once per candidate AFTER the final fit for reporting:
    all-row top-1, conditional (routed) top-1, tool top-1, macro recall excl
    none, abstain on positives, false-route on 100 negatives, recall@3.

Outputs live only under research/jepa/pilot/exp/e1/.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.abspath(os.path.join(PILOT, "..", "..", ".."))
for p in (PILOT, os.path.join(REPO, "model"), REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

import features as feat
import train_head as th
from organ.semantic_route import normalize_text, _negated

E1 = HERE
FEAT_CACHE = os.path.join(E1, "features_e1.npz")
LAYERS = [1, 3, 5, 7]
POOLS = [2, 4, 8]
TAU_GRID = th.TAU_GRID
MARGIN_GRID = th.MARGIN_GRID
K_FOLDS = th.K_FOLDS
FRR_LIMIT = th.FRR_LIMIT
NONE = "none:none"


# ---------------------------------------------------------------- data
def load_rows():
    train = feat.read_rows("train.jsonl")
    val = feat.read_rows("val.jsonl")
    val_texts = [r["text"] for r in val]
    neg_rows = th.build_polarity_negatives(train, val_texts)
    fit = train + neg_rows
    return fit, val, neg_rows


# ------------------------------------------------------------ features
class MultiCapture:
    def __init__(self, model):
        self.layers = {}
        self.handles = []
        for li in LAYERS:
            def mk(idx):
                def hook(mod, inp, out):
                    self.layers[idx] = out[0].detach()
                return hook
            self.handles.append(model.blocks[li].register_forward_hook(mk(li)))
        self.norm_h = None

        def nhook(mod, inp, out):
            self.norm_h = inp[0].detach()
        self.handles.append(model.norm.register_forward_hook(nhook))

    def close(self):
        for h in self.handles:
            h.remove()


def extract_all(texts, cache_key):
    if os.path.exists(FEAT_CACHE):
        z = np.load(FEAT_CACHE, allow_pickle=False)
        if str(z["cache_key"]) == cache_key:
            return {k: z[k].astype(np.float64) for k in z.files if k != "cache_key"}
    model, _cap = feat.load_decoder()
    cap = MultiCapture(model)
    names = []
    for li in LAYERS:
        names.append(f"last_L{li}")
    names.append("last_L7n")
    for k in POOLS:
        names.append(f"meanK{k}")
    names.append("mean_full")
    out = {n: [] for n in names}
    t0 = time.time()
    try:
        for text in texts:
            ids = torch.tensor([feat.prompt_ids(text)], dtype=torch.long)
            with torch.no_grad():
                model(ids)
            seq = cap.norm_h[0]  # (T, 128)
            T = seq.shape[0]
            for li in LAYERS:
                out[f"last_L{li}"].append(cap.layers[li][0, -1].numpy().astype(np.float64))
            out["last_L7n"].append(seq[-1].numpy().astype(np.float64))
            for k in POOLS:
                kk = min(k, T)
                out[f"meanK{k}"].append(seq[-kk:].mean(0).numpy().astype(np.float64))
            out["mean_full"].append(seq.mean(0).numpy().astype(np.float64))
    finally:
        cap.close()
    print(f"extracted {len(texts)} texts in {time.time()-t0:.1f}s", flush=True)
    dat = {n: np.stack(v).astype(np.float32).astype(np.float64) for n, v in out.items()}
    np.savez(FEAT_CACHE, cache_key=np.array(cache_key), **{k: v.astype(np.float32) for k, v in dat.items()})
    return dat


# ------------------------------------------------------------- heads
def fit_linear(X, y, classes, weights=None, steps=th.STEPS, lr=th.LR, wd=th.WD, seed=th.SEED):
    torch.manual_seed(seed)
    n, d = X.shape
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[c] for c in y], dtype=torch.long)
    net = nn.Linear(d, len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss(weight=weights)
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(net(Xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((net(Xt).argmax(1) == yt).float().mean())
    W = net.weight.detach().numpy().astype(np.float32)
    b = net.bias.detach().numpy().astype(np.float32)
    return {"W": W, "b": b, "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "classes": list(classes), "train_acc": round(acc, 4)}


def fit_mlp(X, y, classes, hidden=64, steps=th.STEPS, lr=th.LR, wd=th.WD, seed=th.SEED):
    torch.manual_seed(seed)
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[c] for c in y], dtype=torch.long)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, len(classes)))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(net(Xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((net(Xt).argmax(1) == yt).float().mean())

    def score_parts(model):
        return model

    with torch.no_grad():
        # fold the MLP into W,b only for linear evaluator compatibility is not
        # possible; keep the module and use scores_mlp directly.
        pass
    return {"mlp": net, "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "classes": list(classes), "train_acc": round(acc, 4)}


def scores_of(model, X):
    if "mlp" in model:
        Xt = torch.tensor((X - model["mu"].astype(np.float64)) / model["sd"].astype(np.float64),
                          dtype=torch.float32)
        with torch.no_grad():
            return model["mlp"](Xt).numpy().astype(np.float64)
    Xt = ((X - model["mu"].astype(np.float64)) / model["sd"].astype(np.float64)).astype(np.float32)
    return Xt @ model["W"].T + model["b"]


def softmax(s):
    s = s.astype(np.float64)
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def top2_margin(p):
    part = np.partition(p, -2, axis=1)
    return part[:, -1] - part[:, -2]


def cv_oof(X, y, classes, families, train_fn):
    folds, fold_sizes, nfam = th.group_folds(families, K_FOLDS)
    oof = np.zeros((len(X), len(classes)), dtype=np.float64)
    for j in range(K_FOLDS):
        tr = [i for i, f in enumerate(folds) if f != j]
        te = [i for i, f in enumerate(folds) if f == j]
        m = train_fn(X[tr], [y[i] for i in tr], classes)
        oof[te] = scores_of(m, X[te])
    return oof, folds, fold_sizes, nfam


def select_policy(oof_scores, y, classes, texts, temperature=1.0):
    s = oof_scores / temperature
    probs = softmax(s)
    cls_idx = {c: i for i, c in enumerate(classes)}
    pred = probs.argmax(1)
    true = np.array([cls_idx[c] for c in y], dtype=np.int64)
    none_idx = cls_idx[NONE]
    screened = np.array([_negated(normalize_text(t) or "") for t in texts])
    if screened.any():
        pred = np.where(screened, none_idx, pred)
    p = probs.max(1)
    margin = top2_margin(probs)
    pos = true != none_idx
    neg = ~pos
    ok = pred == true
    not_none = pred != none_idx
    best = None
    for tau in TAU_GRID:
        for mtau in MARGIN_GRID:
            routed = not_none & (p >= tau) & (margin >= mtau)
            tp = int((routed & pos & ok).sum())
            fp = int((routed & ~(pos & ok)).sum())
            fn = int((pos & ~(routed & ok)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            frr = float((routed & neg).sum() / max(1, neg.sum()))
            feasible = frr <= FRR_LIMIT + 1e-12
            key = (1 if feasible else 0, round(f1, 6), -int(routed.sum()))
            if best is None or key > best[0]:
                best = (key, tau, mtau, feasible)
    _k, tau, mtau, feasible = best
    return tau, mtau, feasible, probs, pred, true, none_idx


def evaluate_candidate(model, Xva, val, classes, tau, mtau, temperature=1.0):
    scores = scores_of(model, Xva) / temperature
    probs = softmax(scores)
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = th.labels_ta(val)
    true = np.array([cls_idx[c] for c in y], dtype=np.int64)
    none_idx = cls_idx[NONE]
    pred = probs.argmax(1)
    screened = np.array([_negated(normalize_text(r["text"]) or "") for r in val])
    if screened.any():
        pred = np.where(screened, none_idx, pred)
    routed = (pred != none_idx) & (probs.max(1) >= tau) & (top2_margin(probs) >= mtau)
    pos = true != none_idx
    neg = ~pos
    ok = pred == true
    tp = int((routed & pos & ok).sum())
    fp = int((routed & ~(pos & ok)).sum())
    fn = int((pos & ~(routed & ok)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    all_top1 = float((pred == true).mean())
    positives_top1 = float((pred[pos] == true[pos]).mean()) if pos.any() else 0.0
    routed_acc = float(ok[routed].mean()) if routed.any() else 0.0
    abstain_pos = float((~routed & pos).sum() / max(1, pos.sum()))
    frr = float((routed & neg).sum() / max(1, neg.sum()))
    order = np.argsort(-scores, axis=1)[:, :3]
    recall3 = float((order == true[:, None]).any(axis=1).mean())
    # macro recall excluding none
    recs = []
    for i, c in enumerate(classes):
        if i == none_idx:
            continue
        m = true == i
        if m.sum():
            recs.append(float((pred[m] == i).mean()))
    macro = float(np.mean(recs)) if recs else 0.0
    # tool top-1 from the mapped class + tool-class head separately later
    tool_pred = np.array([classes[i].split(":")[0] for i in pred])
    tool_true = np.array([r["tool"] for r in val])
    tool_top1_all = float((tool_pred == tool_true).mean())
    tool_top1_pos = float((tool_pred[pos] == tool_true[pos]).mean())
    polarity_neg = np.array([r["template_family"].startswith("no_intent") and _negated(normalize_text(r["text"]) or "") for r in val])
    frr_pol = float((routed & neg & polarity_neg).sum() / max(1, (neg & polarity_neg).sum()))
    frr_nonpol = float((routed & neg & ~polarity_neg).sum() / max(1, (neg & ~polarity_neg).sum()))
    return {
        "val_top1_allrow": round(all_top1, 4),
        "val_cond_top1": round(routed_acc, 4),
        "val_positives_top1": round(positives_top1, 4),
        "val_tool_top1": round(tool_top1_all, 4),
        "val_tool_top1_pos": round(tool_top1_pos, 4),
        "val_recall@3": round(recall3, 4),
        "val_macro_recall": round(macro, 4),
        "val_abstain_pos": round(abstain_pos, 4),
        "val_false_route": round(frr, 4),
        "val_false_route_polarity": round(frr_pol, 4),
        "val_false_route_other": round(frr_nonpol, 4),
        "val_routing_precision": round(precision, 4),
        "val_routing_recall_pos": round(recall, 4),
        "val_routing_f1": round(f1, 4),
        "tau": tau, "margin_tau": mtau, "temperature": temperature,
    }


# ------------------------------------------------------------- main
def main():
    t_start = time.time()
    fit, val, neg_rows = load_rows()
    fit_texts = [r["text"] for r in fit]
    val_texts = [r["text"] for r in val]
    y_fit = th.labels_ta(fit)
    classes = sorted(set(y_fit) | {NONE})
    families = [r["template_family"] for r in fit]
    norm_texts = [normalize_text(t) for t in fit_texts + val_texts]
    cache_key = feat.sha256_texts([t or "" for t in norm_texts]) + "|e1|" + ",".join(map(str, LAYERS))
    dat = extract_all(fit_texts + val_texts, cache_key)
    nfit = len(fit)
    # parity check against the hardened feature cache (last position, model.norm)
    z0 = np.load(os.path.join(PILOT, "features.npz"), allow_pickle=False)
    d1 = float(np.abs(dat["last_L7n"][:len(z0["Xtr"])] - z0["Xtr"]).max())
    d2 = float(np.abs(dat["last_L7n"][nfit:] - z0["Xva"]).max())
    print(f"parity last_L7n vs features.npz: train {d1:.2e} val {d2:.2e}", flush=True)
    X = {k: v[:nfit] for k, v in dat.items()}
    XD = {k: v[nfit:] for k, v in dat.items()}
    print(f"fit={nfit} val={len(val)} classes={len(classes)}", flush=True)

    results = {}
    for name in ["last_L7n", "last_L1", "last_L3", "last_L5", "meanK2", "meanK4", "meanK8", "mean_full"]:
        t0 = time.time()
        Xf, Xv = X[name], XD[name]
        oof, _, _, _ = cv_oof(Xf, y_fit, classes, families, fit_linear)
        tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts)
        head = fit_linear(Xf, y_fit, classes)
        res = evaluate_candidate(head, Xv, val, classes, tau, mtau)
        res["cv_feasible"] = feasible
        res["wall_s"] = round(time.time() - t0, 1)
        results[name] = res
        print(name, {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route", "tau", "margin_tau")}, flush=True)

    # concat last + mean_full
    for name, parts in (("last+mean_full", ["last_L7n", "mean_full"]),):
        Xf = np.hstack([X[p] for p in parts])
        Xv = np.hstack([XD[p] for p in parts])
        oof, _, _, _ = cv_oof(Xf, y_fit, classes, families, fit_linear)
        tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts)
        head = fit_linear(Xf, y_fit, classes)
        res = evaluate_candidate(head, Xv, val, classes, tau, mtau)
        res["cv_feasible"] = feasible
        results[name] = res
        if name == "last+mean_full":
            X[name], XD[name] = Xf, Xv
        print(name, {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route", "tau", "margin_tau")}, flush=True)

    # n-gram features (top-512 dims by train doc frequency) + concat
    t0 = time.time()
    ng_fit = feat.hashed_ngram_features(norm_texts[:nfit]).astype(np.float64)
    ng_val = feat.hashed_ngram_features(norm_texts[nfit:]).astype(np.float64)
    freq = (ng_fit != 0).sum(0)
    top = np.argsort(-freq, kind="stable")[:512]
    ng_fit_s = ng_fit[:, top]
    ng_val_s = ng_val[:, top]
    print(f"ngram built in {time.time()-t0:.1f}s nonzeros/dim {int((freq>0).sum())}", flush=True)
    for name, Xf, Xv in (
        ("ngram512", ng_fit_s, ng_val_s),
        ("last+ngram512", np.hstack([X["last_L7n"], ng_fit_s]), np.hstack([XD["last_L7n"], ng_val_s])),
        ("last+ngram128", np.hstack([X["last_L7n"], ng_fit[:, top[:128]]]), np.hstack([XD["last_L7n"], ng_val[:, top[:128]]])),
    ):
        t0 = time.time()
        oof, _, _, _ = cv_oof(Xf, y_fit, classes, families, fit_linear)
        tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts)
        head = fit_linear(Xf, y_fit, classes)
        res = evaluate_candidate(head, Xv, val, classes, tau, mtau)
        res["cv_feasible"] = feasible
        res["wall_s"] = round(time.time() - t0, 1)
        results[name] = res
        print(name, {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route", "tau", "margin_tau")}, flush=True)

    # head variants on the best 128-d representation by val_cond_top1 among hidden-only
    best_name = max(
        ["last_L7n", "last_L1", "last_L3", "last_L5", "meanK2", "meanK4", "meanK8",
         "mean_full", "last+mean_full"],
        key=lambda n: results[n]["val_top1_allrow"],
    )
    print("best hidden feature:", best_name, flush=True)
    Xf, Xv = X[best_name], XD[best_name]

    # class-weighted linear
    counts = {}
    for c in y_fit:
        counts[c] = counts.get(c, 0) + 1
    w = torch.tensor([1.0 / max(1, counts.get(c, 0)) for c in classes], dtype=torch.float32)
    w = w / w.mean()
    oof, _, _, _ = cv_oof(Xf, y_fit, classes, families, lambda Xa, ya, cs: fit_linear(Xa, ya, cs, weights=w))
    tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts)
    head = fit_linear(Xf, y_fit, classes, weights=w)
    res = evaluate_candidate(head, Xv, val, classes, tau, mtau)
    res["cv_feasible"] = feasible
    results["head_class_weighted"] = res
    print("head_class_weighted", {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route")}, flush=True)

    # MLP 64
    oof, _, _, _ = cv_oof(Xf, y_fit, classes, families, lambda Xa, ya, cs: fit_mlp(Xa, ya, cs, hidden=64))
    tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts)
    head = fit_mlp(Xf, y_fit, classes, hidden=64)
    res = evaluate_candidate(head, Xv, val, classes, tau, mtau)
    res["cv_feasible"] = feasible
    results["head_mlp64"] = res
    print("head_mlp64", {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route")}, flush=True)

    # temperature scaling on the linear head: fit T on OOF logits minimizing NLL
    oof, _, _, _ = cv_oof(Xf, y_fit, classes, families, fit_linear)
    cls_idx = {c: i for i, c in enumerate(classes)}
    true_fit = np.array([cls_idx[c] for c in y_fit], dtype=np.int64)
    best_T = 1.0
    best_nll = 1e9
    for T in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
        p = softmax(oof / T)
        nll = float(-np.log(np.clip(p[np.arange(len(true_fit)), true_fit], 1e-12, 1.0)).mean())
        if nll < best_nll:
            best_nll, best_T = nll, T
    tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts, temperature=best_T)
    head = fit_linear(Xf, y_fit, classes)
    res = evaluate_candidate(head, Xv, val, classes, tau, mtau, temperature=best_T)
    res["cv_feasible"] = feasible
    res["best_T"] = best_T
    results["head_temperature"] = res
    print("head_temperature", {"T": best_T, **{k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route")}}, flush=True)

    # L2-normalised hidden + standardize
    def l2norm(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(n, 1e-9)
    Xfl, Xvl = l2norm(Xf), l2norm(Xv)
    oof, _, _, _ = cv_oof(Xfl, y_fit, classes, families, fit_linear)
    tau, mtau, feasible, *_ = select_policy(oof, y_fit, classes, fit_texts)
    head = fit_linear(Xfl, y_fit, classes)
    res = evaluate_candidate(head, Xvl, val, classes, tau, mtau)
    res["cv_feasible"] = feasible
    results["l2_last_L7n"] = res
    print("l2_last_L7n", {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route")}, flush=True)

    out = {
        "n_fit": nfit, "n_val": len(val), "classes": classes,
        "best_hidden_feature": best_name,
        "results": results,
        "wall_s": round(time.time() - t_start, 1),
    }
    with open(os.path.join(E1, "results_e1.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(json.dumps({k: v["val_cond_top1"] for k, v in results.items()}, indent=2))
    print("total wall", out["wall_s"])


if __name__ == "__main__":
    main()
