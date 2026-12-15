"""Train and save the E1 best candidate artifact under exp/e1 only."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

import numpy as np
import torch

import e1_experiment as e1
import train_head as th
import features as feat

ART = os.path.join(HERE, "head_best.npz")


def l2(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-9)


def main():
    fit, val, neg = e1.load_rows()
    y_fit = th.labels_ta(fit)
    classes = sorted(set(y_fit) | {e1.NONE})
    families = [r["template_family"] for r in fit]
    fit_texts = [r["text"] for r in fit]
    nfit = len(fit)
    z = np.load(e1.FEAT_CACHE, allow_pickle=False)
    dat = {k: z[k].astype(np.float64) for k in z.files if k != "cache_key"}
    Xf = np.hstack([l2(dat["last_L7n"][:nfit]), l2(dat["mean_full"][:nfit])])
    Xv = np.hstack([l2(dat["last_L7n"][nfit:]), l2(dat["mean_full"][nfit:])])

    oof, folds, fold_sizes, nfam = e1.cv_oof(Xf, y_fit, classes, families, e1.fit_linear)
    tau, mtau, feasible, probs, pred, true, none_idx = e1.select_policy(
        oof, y_fit, classes, fit_texts
    )
    head = e1.fit_linear(Xf, y_fit, classes)
    res = e1.evaluate_candidate(head, Xv, val, classes, tau, mtau)
    res["cv_feasible"] = bool(feasible)
    res["cv"] = {
        "k_folds": e1.K_FOLDS, "families": nfam, "fold_sizes": fold_sizes,
        "frr_limit": e1.FRR_LIMIT,
        "oof_top1": round(float((pred == true).mean()), 4),
        "oof_routing_f1": th.decision_metrics(probs, pred, true, none_idx, tau, mtau)["routing_f1"],
        "oof_frr": th.decision_metrics(probs, pred, true, none_idx, tau, mtau)["false_route_rate_negatives"],
        "oof_recall@3": round(th.recall_at_k(true, oof), 4),
    }
    meta = {
        "version": 2,
        "kind": "semantic_routing_head",
        "candidate": "E1: last-position hidden L2-normalised + full-prompt mean hidden L2-normalised",
        "class_space": "tool:action",
        "classes": classes,
        "tools": sorted({c.split(":")[0] for c in classes if c != "none:none"}),
        "class_digest": hashlib.sha256("\n".join(classes).encode("utf-8")).hexdigest(),
        "none_label": "none:none",
        "ckpt_binding": {
            "path": "models/rebar-intent-v3d.pt",
            "sha256": feat.sha256_file(feat.CKPT),
            "size": os.path.getsize(feat.CKPT),
        },
        "feature_spec": {
            "checkpoint": "models/rebar-intent-v3d.pt",
            "hook": "model.norm input[0] (pre-norm last-layer residual stream), h: (T, 128)",
            "pool": "concat(l2(h[-1]), l2(h.mean(0)))",
            "l2_normalize_hidden": True,
            "l2_eps": 1e-9,
            "dim": 256,
            "dtype": "float32 (standardized), float64 in features cache",
        },
        "prompt_spec": {
            "eot": 256, "encoding": "utf-8", "suffix": "\\ntool> ",
            "ids": "[256] + list(normalize_text(text).encode('utf-8')) + list(b'\\ntool> ')",
        },
        "preprocess": {
            "standardize": "(x - mu) / sd",
            "mu_sd_source": "train rows only, population std + 1e-6 (fit set includes 281 polarity hard negatives)",
        },
        "decision_policy": {
            "abstain_if": [
                "argmax == none:none", "prob_top1 < tau",
                "prob_top1 - prob_top2 < margin_tau",
                "leading polarity negation",
                "normalized text longer than max_text_bytes",
            ],
            "probabilities": "softmax over the C logits",
            "margin_definition": "prob_top1 - prob_top2 (softmax)",
            "tau": float(tau), "margin_tau": float(mtau),
        },
        "threshold_selection": {
            "method": "grouped 5-fold CV over template_family on TRAIN only (val never used to tune)",
            "objective": "maximize F1 of routed-correct decisions, false-route rate on true none rows <= 0.05, tie: fewer routes",
            "cv": res["cv"],
        },
        "training": {
            "steps": th.STEPS, "lr": th.LR, "weight_decay": th.WD, "seed": th.SEED,
            "optimizer": "Adam full batch", "loss": "cross-entropy",
            "feature_dim": int(Xf.shape[1]), "num_classes": len(classes),
            "train_rows_original": len(fit) - len(neg), "augmented_polarity_negatives": len(neg),
            "train_rows_total": len(fit),
        },
        "split": {
            "source": "research/jepa/data/train.jsonl + val.jsonl",
            "train_rows": len(fit) - len(neg), "val_rows": len(val),
            "train_regression_fit_rows": len(fit),
            "family_and_arg_disjoint": True,
        },
        "created_unix": int(time.time()),
    }
    np.savez(
        ART,
        W=head["W"].astype(np.float32), b=head["b"].astype(np.float32),
        mu=head["mu"].astype(np.float32), sd=head["sd"].astype(np.float32),
        classes=np.array(classes), meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    with open(os.path.join(HERE, "best_metrics.json"), "w") as fh:
        json.dump({"val": res, "artifact": ART, "bytes": os.path.getsize(ART)}, fh, indent=2, sort_keys=True)
    print(json.dumps({k: res[k] for k in ("val_top1_allrow", "val_cond_top1", "val_tool_top1",
                                          "val_macro_recall", "val_abstain_pos", "val_false_route",
                                          "val_recall@3", "tau", "margin_tau", "cv_feasible")}, indent=2))
    print("artifact", ART, os.path.getsize(ART), "bytes")


if __name__ == "__main__":
    main()
