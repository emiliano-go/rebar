"""Phase 4b integration: pick E1 256-d features + E2 weighting/aug on TRAIN CV only.

Configs: class-weight power in {0.0, 0.75, 1.0} x augmentation {on, off}.
Selection is by train-only grouped 5-fold CV over template_family (OOF),
subject to FRR <= 0.05 and abstention-on-positives <= 0.30; val is NOT read
here. The chosen config is saved to chosen_config.json and consumed by
research/jepa/pilot/train_head.py, which evaluates val once after saving the
artifact.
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
EXP_E2 = os.path.join(PILOT, "exp", "e2")
for p in (PILOT, REPO, os.path.join(REPO, "model"), EXP_E2):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

import features as feat
import train_head as th
import e2_experiment as e2


def main():
    t0 = time.time()
    train = feat.read_rows("train.jsonl")
    val = feat.read_rows("val.jsonl")
    val_texts = [r["text"] for r in val]
    neg_rows = th.build_polarity_negatives(train, val_texts)
    aug_rows, aug_stats = e2.build_augmented(train, val_texts)
    fit_base = train + neg_rows
    texts_all = ([r["text"] for r in fit_base]
                 + [r["text"] for r in aug_rows]
                 + val_texts)
    print(f"extracting {len(texts_all)} texts (fit_base={len(fit_base)} aug={len(aug_rows)} val={len(val)})", flush=True)
    X_all = feat.load_or_build_route_features(texts_all)
    nb = len(fit_base)
    na = len(aug_rows)
    X_base = X_all[:nb]
    X_aug = X_all[nb:nb + na]
    X_val_unused = X_all[nb + na:]  # extracted for cache continuity; never read here
    del X_val_unused

    classes = sorted({f"{r['tool']}:{r['action']}" for r in fit_base} | {"none:none"})
    results = []
    for use_aug in (False, True):
        rows = fit_base + (aug_rows if use_aug else [])
        X = np.vstack([X_base, X_aug]) if use_aug else X_base
        y = [f"{r['tool']}:{r['action']}" for r in rows]
        fams = [r["template_family"] for r in rows]
        texts = [r["text"] for r in rows]
        for power in (0.0, 0.75, 1.0):
            t1 = time.time()
            folds, sizes, nfam = th.group_folds(fams)
            oof = e2.oof_scores(X, y, classes, folds, weights_power=power)
            probs, pred, none_idx = e2.probs_and_idx(oof, classes, texts, screen=True)
            cls_idx = {c: i for i, c in enumerate(classes)}
            true_idx = np.array([cls_idx[c] for c in y], dtype=np.int64)
            tau, mtau = e2.select_thresholds(
                probs, pred, true_idx, none_idx, texts,
                objective="f1", abstain_pos_limit=0.30,
            )
            res = e2.metrics_for(probs, pred, true_idx, none_idx, classes, tau, mtau)
            res.update({
                "weights_power": power,
                "use_aug": use_aug,
                "tau": tau,
                "margin_tau": mtau,
                "k_folds": th.K_FOLDS,
                "families": nfam,
                "fit_rows": len(rows),
                "wall_s": round(time.time() - t1, 1),
            })
            results.append(res)
            print(
                f"aug={int(use_aug)} pw={power} top1={res['top1_all']} "
                f"macro={res['macro_recall_excl_none']} cond={res['conditional_top1_routed_pos']} "
                f"abst_pos={res['abstention_rate_positives']} frr={res['false_route_rate_negatives']} "
                f"tau={tau} margin={mtau} ({res['wall_s']}s)", flush=True
            )

    feasible = [r for r in results
                if r["false_route_rate_negatives"] <= 0.05 + 1e-12
                and r["abstention_rate_positives"] <= 0.30 + 1e-12]
    pool = feasible or results
    best = max(pool, key=lambda r: (round(r["top1_all"], 6),
                                    round(r["macro_recall_excl_none"], 6),
                                    -int(r["fit_rows"])))
    out = {
        "selection": "train-only grouped 5-fold CV over template_family; "
                     "max OOF top1_all subject to FRR<=0.05 and abstain_pos<=0.30, tie macro",
        "features": "concat(l2(h[-1]), l2(h.mean(0))) 256-d, pre-norm last layer (model.norm)",
        "aug_stats": aug_stats,
        "configs": results,
        "chosen": best,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "chosen_config.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("CHOSEN:", json.dumps({k: best[k] for k in (
        "use_aug", "weights_power", "tau", "margin_tau", "top1_all",
        "macro_recall_excl_none", "conditional_top1_routed_pos",
        "abstention_rate_positives", "false_route_rate_negatives")}))


if __name__ == "__main__":
    main()
