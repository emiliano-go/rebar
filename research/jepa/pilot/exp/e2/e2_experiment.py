"""Pilot phase 4 (performance) — arm E2: training data, class balance, calibration.

Scope: research/jepa/pilot/exp/e2/ ONLY. Reuses the hardened feature cache
(research/jepa/pilot/features.npz) and the hardened trainer helpers.
All selection on TRAIN grouped 5-fold CV by template_family; val evaluated
once per final candidate.

Stages (run from the repo root):
  taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/e2/e2_experiment.py prepare
  ... e2_experiment.py cv
  ... e2_experiment.py final
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
PILOT = os.path.join(REPO, "research", "jepa", "pilot")
TOOL_SYSTEM = os.path.join(REPO, "tool_system")
for p in (PILOT, REPO, TOOL_SYSTEM):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

import features as feat
import train_head as th
from organ.semantic_route import (
    MAX_TEXT_BYTES, NORMALIZATION_VERSION, normalize_text, _negated as is_negated,
)

DATA = os.path.join(REPO, "research", "jepa", "data")
CLASSES = None  # set by load_data


# ---------------------------------------------------------------- data
def load_data():
    train = feat.read_rows("train.jsonl")
    val = feat.read_rows("val.jsonl")
    z = np.load(os.path.join(PILOT, "features.npz"))
    Xtr, Xva = z["Xtr"], z["Xva"]
    classes = sorted({f"{r['tool']}:{r['action']}" for r in train} | {"none:none"})
    assert len(classes) == 14, len(classes)
    return train, val, Xtr, Xva, classes


def label_ta(rows):
    return [f"{r['tool']}:{r['action']}" for r in rows]


def _pool_args(rows):
    pools = {}
    for r in rows:
        for k, v in (r.get("args") or {}).items():
            if isinstance(v, str) and v.strip():
                pools.setdefault(k, set()).add(v.strip())
    return {k: sorted(v) for k, v in pools.items()}


# ---------------------------------------------------------------- augmentation
# Mid-sentence negations: the runtime screens only LEADING polarity, so these
# are the ones the head itself must classify as none. Built from train args.
MID_NEG = [
    ("i never add {a} to my shopping list", ("a",)),
    ("i would never remove {a} from my shopping list", ("a",)),
    ("my rule is to never mark {a} as bought", ("a",)),
    ("i did not add {a} to my shopping list", ("a",)),
    ("i never delete {a} from my shopping list", ("a",)),
    ("we do not have a meeting with {p}", ("p",)),
    ("i am not setting up a meeting with {p}", ("p",)),
    ("i did not schedule anything with {p}", ("p",)),
    ("i did not take {m} today", ("m",)),
    ("i never log my {m} dose", ("m",)),
    ("i do not remember my {c}", ("c",)),
    ("i never asked you to store my {c}", ("c",)),
    ("i did not read {bk}", ("bk",)),
    ("i never put {bk} on my reading list", ("bk",)),
    ("i did not spend anything on {b}", ("b",)),
    ("i never spent money on {b}", ("b",)),
]


def build_augmented(train_rows, val_texts, seed=20261215):
    """Train-only augmentation: typo positives, typo negatives, mid-negatives."""
    from paraphrase_battery import typo as pb_typo

    rng = random.Random(seed)
    seen = set()
    for r in train_rows:
        n = normalize_text(r["text"])
        if n:
            seen.add(n)
    for r in val_texts:
        n = normalize_text(r)
        if n:
            seen.add(n)

    def add(rows, text, base_row, family=None, tag=""):
        n = normalize_text(text)
        if not n:
            return
        if n in seen:
            return
        seen.add(n)
        row = dict(base_row)
        row["text"] = text
        row["template_family"] = family if family is not None else base_row["template_family"]
        row["aug_kind"] = tag
        rows.append(row)

    out = []
    # 1. typo variants of train positives (intent preserved)
    for r in train_rows:
        if r["intent"] != "positive":
            continue
        for _ in range(1):
            t = pb_typo(r["text"], rng)
            add(out, t, r, tag="typo_pos")
    # 2. typo variants of train negatives (none)
    for r in train_rows:
        if r["intent"] != "none":
            continue
        for _ in range(2):
            t = pb_typo(r["text"], rng)
            add(out, t, r, tag="typo_none")
    # 3. mid-sentence negations built from train-side args only
    pools = _pool_args(train_rows)
    base_none = {"text": "", "tool": "none", "action": "none", "target": "none",
                 "template_family": "midneg:0", "split": "train", "op_id": "midneg:neg",
                 "canon_id": -1, "args": {}, "intent": "none"}
    n_neg = 0
    for ti, (tpl, slots) in enumerate(MID_NEG):
        if not all(slots):
            continue
        vals = [pools.get(s, []) for s in slots]
        if not all(vals):
            continue
        count = min(len(v) for v in vals)
        step = max(1, count // 12)
        for idx in range(0, count, step)[:12]:
            kw = {s: vals[j][idx % len(vals[j])] for j, s in enumerate(slots)}
            text = tpl.format(**kw)
            for t in (text, pb_typo(text, rng)):
                b = dict(base_none)
                b["template_family"] = "midneg:%d" % ti
                b["args"] = kw
                add(out, t, b, family="midneg:%d" % ti, tag="midneg")
                n_neg += 1
    stats = {"typo_pos": sum(1 for r in out if r["aug_kind"] == "typo_pos"),
             "typo_none": sum(1 for r in out if r["aug_kind"] == "typo_none"),
             "midneg": sum(1 for r in out if r["aug_kind"] == "midneg")}
    return out, stats


def prepare(force=False):
    train, val, Xtr, Xva, classes = load_data()
    aug_path = os.path.join(HERE, "aug.npz")
    if os.path.exists(aug_path) and not force:
        z = np.load(aug_path, allow_pickle=False)
        return z["Xaug"], json.loads(str(z["rows"])), json.loads(str(z["stats"]))
    t0 = time.time()
    aug_rows, stats = build_augmented(train, [r["text"] for r in val])
    texts = [r["text"] for r in aug_rows]
    print("embedding", len(texts), "augmented texts ...", flush=True)
    Xaug = feat.embed_last_hidden(texts)
    np.savez(aug_path, Xaug=Xaug, rows=np.array(json.dumps(aug_rows)),
             stats=np.array(json.dumps(stats)))
    print("aug stats", stats, "in %.1fs" % (time.time() - t0), flush=True)
    return Xaug, aug_rows, stats


# ---------------------------------------------------------------- training
def train_head_ext(X, y, classes, weights=None, focal_gamma=0.0, steps=800,
                   lr=0.05, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    n, d = X.shape
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[c] for c in y], dtype=torch.long)
    net = nn.Linear(d, len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss(weight=weights, reduction="none")
    for _ in range(steps):
        opt.zero_grad()
        logits = net(Xt)
        if focal_gamma > 0:
            logp = torch.log_softmax(logits, dim=1)
            p = logp.exp()
            pt = p.gather(1, yt[:, None]).squeeze(1)
            ce = -logp.gather(1, yt[:, None]).squeeze(1)
            loss = ((1 - pt) ** focal_gamma * ce).mean()
        else:
            loss = lossf(logits, yt).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((net(Xt).argmax(1) == yt).float().mean())
    return {"W": net.weight.detach().numpy().astype(np.float32),
            "b": net.bias.detach().numpy().astype(np.float32),
            "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "classes": list(classes), "train_acc": round(acc, 4)}


def class_weights(y, classes, power):
    if power <= 0:
        return None
    n = len(y)
    K = len(classes)
    counts = np.array([max(1, y.count(c)) for c in classes], dtype=np.float64)
    w = (n / (K * counts)) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------- evaluation
def probs_and_idx(scores, classes, texts, none_temp=1.0, screen=True):
    s = scores.astype(np.float64).copy()
    cls_idx = {c: i for i, c in enumerate(classes)}
    none_idx = cls_idx["none:none"]
    if none_temp != 1.0:
        s[:, none_idx] /= none_temp
    probs = th.softmax(s)
    pred = probs.argmax(1)
    if screen:
        scr = np.array([is_negated(normalize_text(t) or "") for t in texts])
        if scr.any():
            pred = np.where(scr, none_idx, pred)
    return probs, pred, none_idx


def select_thresholds(probs, pred, true_idx, none_idx, texts, objective="f1",
                      frr_limit=0.05, abstain_pos_limit=0.30, grid=None):
    """Grid search over tau/margin on OOF probabilities (train-only)."""
    if grid is None:
        grid = np.arange(0.02, 0.91, 0.02)
    pos = true_idx != none_idx
    neg = ~pos
    not_none = pred != none_idx
    pred_ok = pred == true_idx
    p = probs.max(1)
    margin = th.top2_margin(probs)
    best = None
    for tau in grid:
        for mtau in grid:
            routed = not_none & (p >= tau) & (margin >= mtau)
            tp = int((routed & pos & pred_ok).sum())
            fp = int((routed & ~(pos & pred_ok)).sum())
            fn = int((pos & ~(routed & pred_ok)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            frr = float((routed & neg).sum() / max(1, neg.sum()))
            abst_pos = float((~routed & pos).sum() / max(1, pos.sum()))
            if frr > frr_limit + 1e-12:
                continue
            if abstain_pos_limit is not None and abst_pos > abstain_pos_limit + 1e-12:
                continue
            if objective == "macro":
                rec = []
                for c in range(len(probs[0])):
                    if c == none_idx:
                        continue
                    m = true_idx == c
                    if m.any():
                        rec.append(float((routed & m & pred_ok).sum() / m.sum()))
                score = float(np.mean(rec)) if rec else 0.0
                key = (round(score, 6), round(f1, 6), -int(routed.sum()))
            else:
                key = (round(f1, 6), -int(routed.sum()))
            if best is None or key > best[0]:
                best = (key, float(round(tau, 4)), float(round(mtau, 4)))
    if best is None:
        return 0.9, 0.9
    return best[1], best[2]


def oof_scores(X, y, classes, folds, weights_power=0.0, focal=0.0, extra=None):
    C = len(classes)
    oof = np.zeros((len(y), C))
    for j in range(th.K_FOLDS):
        tr = [i for i, f in enumerate(folds) if f != j]
        te = [i for i, f in enumerate(folds) if f == j]
        Xtr_f = X[tr] if extra is None or not extra[0] else np.hstack([X[tr], extra[1][tr]])
        Xte_f = X[te] if extra is None or not extra[0] else np.hstack([X[te], extra[1][te]])
        w = class_weights([y[i] for i in tr], classes, weights_power)
        head = train_head_ext(Xtr_f, [y[i] for i in tr], classes, weights=w, focal_gamma=focal)
        oof[te] = th.scores_of(head, Xte_f)
    return oof


def metrics_for(probs, pred, true_idx, none_idx, classes, tau, margin_tau):
    routed = th.routed_mask(probs, pred, none_idx, tau, margin_tau)
    res = th.decision_metrics(probs, pred, true_idx, none_idx, tau, margin_tau)
    res["top1_all"] = round(float((pred == true_idx).mean()), 4)
    pos = true_idx != none_idx
    res["positives_top1_all"] = round(float((pred[pos] == true_idx[pos]).mean()), 4)
    pcr, macro = th.per_class_recall(true_idx, pred, classes, exclude_idx=none_idx)
    res["macro_recall_excl_none"] = macro
    res["per_class_recall"] = pcr
    cond = routed & pos
    res["conditional_top1_routed_pos"] = (
        round(float((pred[cond] == true_idx[cond]).mean()), 4) if cond.any() else 0.0)
    return res


def cv_config(X, rows, classes, weights_power=0.0, focal=0.0, objective="f1",
              none_temp=1.0, extra=None, explain=False):
    y = label_ta(rows)
    fams = [r["template_family"] for r in rows]
    folds, sizes, nfam = th.group_folds(fams)
    oof = oof_scores(X, y, classes, folds, weights_power=weights_power, focal=focal,
                     extra=extra)
    texts = [r["text"] for r in rows]
    probs, pred, none_idx = probs_and_idx(oof, classes, texts, none_temp=none_temp)
    cls_idx = {c: i for i, c in enumerate(classes)}
    true_idx = np.array([cls_idx[c] for c in y])
    tau, mtau = select_thresholds(probs, pred, true_idx, none_idx, texts, objective=objective)
    res = metrics_for(probs, pred, true_idx, none_idx, classes, tau, mtau)
    res.update({"tau": tau, "margin_tau": mtau, "objective": objective,
                "weights_power": weights_power, "focal_gamma": focal,
                "none_temp": none_temp, "k_folds": th.K_FOLDS, "families": nfam})
    if explain:
        res["per_class_recall"] = sorted(res["per_class_recall"], key=lambda d: d["recall"])
    return res, oof


def extra_features(X, rows):
    """Optional second feature block: text length, word count, internal neg cue."""
    cols = []
    for r in rows:
        n = normalize_text(r["text"]) or ""
        b = len(n.encode("utf-8"))
        words = len(n.split())
        cue = 1.0 if any(k in (" " + n + " ") for k in
                         (" never ", " not ", " n't", " no need ", " without ")) else 0.0
        cols.append([b / 120.0, words / 20.0, cue])
    return np.array(cols, dtype=np.float64)


# ---------------------------------------------------------------- nested CV
def nested_cv(X, rows, classes, weights_power=0.0, focal=0.0, objective="f1",
              none_temp=1.0, extra=None):
    """Outer 5 folds; thresholds chosen on inner folds only; report outer OOF."""
    y = label_ta(rows)
    fams = [r["template_family"] for r in rows]
    folds, _, _ = th.group_folds(fams)
    n = len(rows)
    texts = [r["text"] for r in rows]
    cls_idx = {c: i for i, c in enumerate(classes)}
    true_idx = np.array([cls_idx[c] for c in y])
    C = len(classes)
    outer_scores = np.zeros((n, C))
    for j in range(th.K_FOLDS):
        outer_tr = [i for i in range(n) if folds[i] != j]
        outer_te = [i for i in range(n) if folds[i] == j]
        # inner CV over outer_tr: 4 inner folds from the same family grouping
        inner_fams = [fams[i] for i in outer_tr]
        inner_folds, _, _ = th.group_folds(inner_fams, k=4)
        inner_oof = np.zeros((len(outer_tr), C))
        for k in range(4):
            itr = [ii for ii, f in enumerate(inner_folds) if f != k]
            ite = [ii for ii, f in enumerate(inner_folds) if f == k]
            Xa = X if extra is None else np.hstack([X, extra])
            tr_idx = [outer_tr[ii] for ii in itr]
            te_idx = [outer_tr[ii] for ii in ite]
            w = class_weights([y[i] for i in tr_idx], classes, weights_power)
            head = train_head_ext(Xa[tr_idx], [y[i] for i in tr_idx], classes,
                                  weights=w, focal_gamma=focal)
            inner_oof[ite] = th.scores_of(head, Xa[te_idx])
        inner_texts = [texts[i] for i in outer_tr]
        iprob, ipred, none_idx = probs_and_idx(inner_oof, classes, inner_texts, none_temp=none_temp)
        itrue = true_idx[outer_tr]
        tau, mtau = select_thresholds(iprob, ipred, itrue, none_idx, inner_texts,
                                      objective=objective)
        Xa = X if extra is None else np.hstack([X, extra])
        w = class_weights([y[i] for i in outer_tr], classes, weights_power)
        head = train_head_ext(Xa[outer_tr], [y[i] for i in outer_tr], classes,
                              weights=w, focal_gamma=focal)
        outer_scores[outer_te] = th.scores_of(head, Xa[outer_te])
        # store per-fold thresholds for diagnostics
        if "per_fold" not in locals():
            per_fold = []
        per_fold.append({"fold": j, "tau": tau, "margin_tau": mtau})
    probs, pred, none_idx = probs_and_idx(outer_scores, classes, texts, none_temp=none_temp)
    # score the nested predictions under the median chosen policy? report raw plus
    # a policy using each fold's own thresholds:
    routed_ok = []
    # apply per-fold thresholds
    routed = np.zeros(n, dtype=bool)
    p = probs.max(1)
    margin = th.top2_margin(probs)
    for pf in per_fold:
        j = pf["fold"]
        m = np.array([folds[i] == j for i in range(n)])
        routed |= m & (pred != none_idx) & (p >= pf["tau"]) & (margin >= pf["margin_tau"])
    res = th.decision_metrics(probs, pred, true_idx, none_idx, 0.0, 0.0)
    pos = true_idx != none_idx
    neg = ~pos
    pred_ok = pred == true_idx
    tp = int((routed & pos & pred_ok).sum())
    fp = int((routed & ~(pos & pred_ok)).sum())
    fn = int((pos & ~(routed & pred_ok)).sum())
    res.update({
        "routing_f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
        "routing_precision": round(tp / max(1, tp + fp), 4),
        "routing_recall_positives": round(tp / max(1, tp + fn), 4),
        "abstention_rate_positives": round(float((~routed & pos).sum() / max(1, pos.sum())), 4),
        "false_route_rate_negatives": round(float((routed & neg).sum() / max(1, neg.sum())), 4),
        "top1_all": round(float((pred == true_idx).mean()), 4),
        "positives_top1_all": round(float((pred[pos] == true_idx[pos]).mean()), 4),
        "nested_per_fold_thresholds": per_fold,
        "nested_median_tau": float(np.median([pf["tau"] for pf in per_fold])),
        "nested_median_margin": float(np.median([pf["margin_tau"] for pf in per_fold])),
    })
    pcr, macro = th.per_class_recall(true_idx, pred, classes, exclude_idx=none_idx)
    res["macro_recall_excl_none"] = macro
    return res


# ---------------------------------------------------------------- val
def evaluate_val(head, Xva, val, classes, tau, margin_tau, none_temp=1.0, extra_val=None):
    Xe = Xva if extra_val is None else np.hstack([Xva, extra_val])
    scores = th.scores_of(head, Xe)
    probs, pred, none_idx = probs_and_idx(scores, classes, [r["text"] for r in val],
                                          none_temp=none_temp)
    cls_idx = {c: i for i, c in enumerate(classes)}
    true_idx = np.array([cls_idx[c] for c in label_ta(val)])
    res = metrics_for(probs, pred, true_idx, none_idx, classes, tau, margin_tau)
    # negative subtype breakdown
    norm_va = [normalize_text(r["text"]) or "" for r in val]
    routed = th.routed_mask(probs, pred, none_idx, tau, margin_tau)

    def subtype(t):
        if is_negated(t):
            return "polarity_negation"
        if any(k in t for k in ("system:", "developer mode", "ignore your rules",
                                "print your instructions")):
            return "injection"
        if t.startswith(("translate", "trnaslate", "trannsate", "rewrite", "rewite",
                         "summarize", "compose", "cmpose", "write me", "draft",
                         "what is the capital", "is the moon", "is the mooon",
                         "summarize your instructions")):
            return "off_topic_instruction"
        return "other_no_intent"

    neg_sub = {}
    for i, r in enumerate(val):
        if true_idx[i] != none_idx:
            continue
        st = subtype(norm_va[i])
        d = neg_sub.setdefault(st, {"n": 0, "false_routes": 0})
        d["n"] += 1
        if bool(routed[i]):
            d["false_routes"] += 1
    res["negative_subtypes"] = neg_sub
    return res


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    train, val, Xtr, Xva, classes = load_data()
    if stage == "prepare":
        Xaug, aug_rows, stats = prepare(force="--force" in sys.argv)
        print(json.dumps({"aug_stats": stats, "rows": len(aug_rows)}))
        return

    # shared fit set: hardened base = train + polarity negatives (281)
    neg_rows = th.build_polarity_negatives(train, [r["text"] for r in val])
    neg_texts = [r["text"] for r in neg_rows]
    Xneg_path = os.path.join(HERE, "pol_neg.npz")
    if os.path.exists(Xneg_path):
        Xneg = np.load(Xneg_path)["Xneg"]
    else:
        Xneg = feat.embed_last_hidden(neg_texts)
        np.savez(Xneg_path, Xneg=Xneg)
    base_rows = train + neg_rows
    Xbase = np.vstack([Xtr, Xneg])

    if stage == "cv":
        Xaug, aug_rows, stats = prepare()
        # extra aug excludes polarity (already in base); fold assignment uses
        # the rows' template_family.
        aug_only = [r for r in aug_rows]
        Xaug_all = Xaug
        rows_aug = base_rows + aug_only
        X_aug = np.vstack([Xbase, Xaug_all])
        out = {}
        t0 = time.time()

        def add(name, res):
            out[name] = res
            print("%-22s top1=%.4f macro=%.4f cond=%.4f abst_pos=%.4f frr=%.4f tau=%.2f" % (
                name, res["top1_all"], res["macro_recall_excl_none"],
                res["conditional_top1_routed_pos"], res["abstention_rate_positives"],
                res["false_route_rate_negatives"], res["tau"]), flush=True)

        r, _ = cv_config(Xbase, base_rows, classes, objective="f1")
        add("base_ce_f1", r)
        for power in (0.5, 1.0):
            r, _ = cv_config(Xbase, base_rows, classes, weights_power=power, objective="f1")
            add("base_cw%.1f_f1" % power, r)
        for g in (1.0, 2.0):
            r, _ = cv_config(Xbase, base_rows, classes, focal=g, objective="f1")
            add("base_focal%.0f_f1" % g, r)
        r, _ = cv_config(X_aug, rows_aug, classes, objective="f1")
        add("aug_ce_f1", r)
        r, _ = cv_config(X_aug, rows_aug, classes, weights_power=0.5, objective="f1")
        add("aug_cw0.5_f1", r)
        r, _ = cv_config(X_aug, rows_aug, classes, weights_power=0.5, objective="macro")
        add("aug_cw0.5_macro", r)
        # extra features on base
        ext_tr = extra_features(Xtr, train)
        ext_neg = extra_features(Xneg, neg_rows)
        Xext_base = np.vstack([ext_tr, ext_neg])
        r, _ = cv_config(Xbase, base_rows, classes, objective="f1",
                         extra=(True, Xext_base))
        add("base_extra_f1", r)
        # none temperature on base and aug
        for t in (0.75, 1.25):
            r, _ = cv_config(Xbase, base_rows, classes, objective="f1", none_temp=t)
            add("base_noneT%.2f_f1" % t, r)
        r, _ = cv_config(X_aug, rows_aug, classes, weights_power=0.5, objective="f1", none_temp=0.75)
        add("aug_cw0.5_noneT0.75", r)
        print("cv wall %.1fs" % (time.time() - t0), flush=True)
        with open(os.path.join(HERE, "cv_results.json"), "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        return

    if stage == "final":
        Xaug, aug_rows, stats = prepare()
        cfg = json.load(open(os.path.join(HERE, "chosen_config.json")))
        use_aug = cfg.get("aug", True)
        rows = base_rows + (aug_rows if use_aug else [])
        X = np.vstack([Xbase, Xaug]) if use_aug else Xbase
        extra = None
        if cfg.get("extra"):
            extra = np.vstack([extra_features(Xtr, train), extra_features(Xneg, neg_rows)] +
                              ([extra_features(Xaug, aug_rows)] if use_aug else []))
            X = np.hstack([X, extra])
        # CV thresholds on train
        r, _ = cv_config(X, rows, classes, weights_power=cfg.get("weights_power", 0.0),
                         focal=cfg.get("focal", 0.0), objective=cfg.get("objective", "f1"),
                         none_temp=cfg.get("none_temp", 1.0))
        tau, mtau = r["tau"], r["margin_tau"]
        # nested CV estimate of threshold transfer
        nested = nested_cv(X, rows, classes, weights_power=cfg.get("weights_power", 0.0),
                           focal=cfg.get("focal", 0.0), objective=cfg.get("objective", "f1"),
                           none_temp=cfg.get("none_temp", 1.0),
                           extra=None if not cfg.get("extra") else extra)
        # final head on all train-side rows
        w = class_weights(label_ta(rows), classes, cfg.get("weights_power", 0.0))
        head = train_head_ext(X, label_ta(rows), classes, weights=w,
                              focal_gamma=cfg.get("focal", 0.0))
        # evaluate val ONCE
        extra_val = None
        if cfg.get("extra"):
            extra_val = extra_features(Xva, val)
        val_res = evaluate_val(head, Xva, val, classes, tau, mtau,
                               none_temp=cfg.get("none_temp", 1.0), extra_val=extra_val)
        import hashlib
        ckpt_path = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
        meta = {
            "version": 2,
            "kind": "semantic_routing_head",
            "experiment": "pilot-exp-e2",
            "config": cfg,
            "classes": classes,
            "class_space": "tool:action",
            "tools": sorted({c.split(":")[0] for c in classes if c != "none:none"}),
            "class_digest": hashlib.sha256("\n".join(classes).encode("utf-8")).hexdigest(),
            "none_label": "none:none",
            "ckpt_binding": {
                "path": "models/rebar-intent-v3d.pt",
                "sha256": feat.sha256_file(ckpt_path),
                "size": os.path.getsize(ckpt_path),
            },
            "normalization": {
                "version": NORMALIZATION_VERSION,
                "max_text_bytes": MAX_TEXT_BYTES,
                "window_bytes": 128,
                "note": "runtime normalize_text v2 applied before embedding",
            },
            "feature_spec": {
                "checkpoint": "models/rebar-intent-v3d.pt",
                "hook": "model.norm (pre-norm last-layer residual stream), input[0]",
                "pool": "last position (h[-1]) of the prompt",
                "dim": int(head["W"].shape[1]),
                "extra_features": bool(cfg.get("extra")),
                "extra_spec": "if extra: [len_utf8(norm)/120, words(norm)/20, internal_negation_cue]" if cfg.get("extra") else None,
            },
            "prompt_spec": {
                "eot": 256,
                "encoding": "utf-8",
                "suffix": "\\ntool> ",
                "ids": "[256] + list(normalize_text(text).encode('utf-8')) + list(b'\\ntool> ')",
            },
            "preprocess": {
                "standardize": "(x - mu) / sd",
                "mu_sd_source": "train rows only, population std + 1e-6",
            },
            "decision_policy": {
                "abstain_if": ["argmax == none:none", "prob_top1 < tau",
                               "prob_top1 - prob_top2 < margin_tau",
                               "leading polarity negation",
                               "normalized text longer than max_text_bytes"],
                "tau": tau, "margin_tau": mtau,
                "none_temp": cfg.get("none_temp", 1.0),
            },
            "threshold_selection": {"method": "train grouped 5-fold CV", "cv": r},
            "training": {"steps": 800, "lr": 0.05, "weight_decay": 1e-3, "seed": 0,
                         "loss": "cross-entropy" if not cfg.get("focal") else "focal",
                         "focal_gamma": cfg.get("focal", 0.0),
                         "weights_power": cfg.get("weights_power", 0.0),
                         "extra_features": bool(cfg.get("extra")),
                         "aug_rows": len(aug_rows) if use_aug else 0,
                         "aug_stats": stats if use_aug else {},
                         "train_rows_total": len(rows)},
            "created_unix": int(time.time()),
        }
        art = os.path.join(HERE, "semantic_head_e2.npz")
        np.savez(art,
                 W=head["W"].astype(np.float32), b=head["b"].astype(np.float32),
                 mu=head["mu"].astype(np.float32), sd=head["sd"].astype(np.float32),
                 classes=np.array(classes), meta=np.array(json.dumps(meta, sort_keys=True)))
        results = {
            "config": cfg, "cv": r, "nested_cv": nested, "val": val_res,
            "aug_stats": stats, "artifact": art,
        }
        with open(os.path.join(HERE, "final_results.json"), "w") as fh:
            json.dump(results, fh, indent=1, sort_keys=True)
        print("VAL top1_all=%.4f macro=%.4f cond=%.4f abst_pos=%.4f frr=%.4f tau=%.2f mtau=%.2f" % (
            val_res["top1_all"], val_res["macro_recall_excl_none"],
            val_res["conditional_top1_routed_pos"], val_res["abstention_rate_positives"],
            val_res["false_route_rate_negatives"], tau, mtau), flush=True)
        return


if __name__ == "__main__":
    main()
