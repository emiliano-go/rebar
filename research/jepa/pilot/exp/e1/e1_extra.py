"""E1 extra: L2-normalised hidden combinations and head variants on it."""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import e1_experiment as e1
import train_head as th
import features as feat

PILOT = e1.PILOT


def l2(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-9)


def main():
    fit, val, neg = e1.load_rows()
    fit_texts = [r["text"] for r in fit]
    val_texts = [r["text"] for r in val]
    y_fit = th.labels_ta(fit)
    classes = sorted(set(y_fit) | {e1.NONE})
    families = [r["template_family"] for r in fit]
    nfit = len(fit)
    z = np.load(e1.FEAT_CACHE, allow_pickle=False)
    dat = {k: z[k].astype(np.float64) for k in z.files if k != "cache_key"}
    X = {k: v[:nfit] for k, v in dat.items()}
    XD = {k: v[nfit:] for k, v in dat.items()}
    L7 = X["last_L7n"]; L7v = XD["last_L7n"]
    MF = X["mean_full"]; MFv = XD["mean_full"]
    ngram_fit = feat.hashed_ngram_features(([e1.normalize_text(t) or "" for t in fit_texts])).astype(np.float64)
    ngram_val = feat.hashed_ngram_features(([e1.normalize_text(t) or "" for t in val_texts])).astype(np.float64)
    freq = (ngram_fit != 0).sum(0)
    top = np.argsort(-freq, kind="stable")

    combos = {
        "l2_last+mean_full": (np.hstack([l2(L7), MF]), np.hstack([l2(L7v), MFv])),
        "l2_last+l2_mean_full": (np.hstack([l2(L7), l2(MF)]), np.hstack([l2(L7v), l2(MFv)])),
        "l2_last+ngram64": (np.hstack([l2(L7), ngram_fit[:, top[:64]]]), np.hstack([l2(L7v), ngram_val[:, top[:64]]])),
    }
    out = {}
    for name, (Xf, Xv) in combos.items():
        t0 = time.time()
        oof, _, _, _ = e1.cv_oof(Xf, y_fit, classes, families, e1.fit_linear)
        tau, mtau, feasible, *_ = e1.select_policy(oof, y_fit, classes, fit_texts)
        head = e1.fit_linear(Xf, y_fit, classes)
        res = e1.evaluate_candidate(head, Xv, val, classes, tau, mtau)
        res["cv_feasible"] = feasible
        res["wall_s"] = round(time.time() - t0, 1)
        out[name] = res
        print(name, {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route")}, flush=True)

    # head variants on l2_last
    L2f, L2v = l2(L7), l2(L7v)
    counts = {}
    for c in y_fit:
        counts[c] = counts.get(c, 0) + 1
    w = torch.tensor([1.0 / max(1, counts.get(c, 0)) for c in classes], dtype=torch.float32)
    w = w / w.mean()
    for name, fn in (
        ("l2_head_weighted", lambda Xa, ya, cs: e1.fit_linear(Xa, ya, cs, weights=w)),
        ("l2_head_mlp64", lambda Xa, ya, cs: e1.fit_mlp(Xa, ya, cs, hidden=64)),
    ):
        t0 = time.time()
        oof, _, _, _ = e1.cv_oof(L2f, y_fit, classes, families, fn)
        tau, mtau, feasible, *_ = e1.select_policy(oof, y_fit, classes, fit_texts)
        head = fn(L2f, y_fit, classes)
        res = e1.evaluate_candidate(head, L2v, val, classes, tau, mtau)
        res["cv_feasible"] = feasible
        res["wall_s"] = round(time.time() - t0, 1)
        out[name] = res
        print(name, {k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_macro_recall", "val_abstain_pos", "val_false_route")}, flush=True)

    with open(os.path.join(HERE, "results_extra.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("done", list(out))


if __name__ == "__main__":
    main()
