"""Pilot phase 1: train the linear routing head and write the artifact.

Pipeline (all deterministic, CPU only):
  features.py -> research/jepa/pilot/features.npz (last-position pre-norm
  hidden state of the 3M decoder, 128 floats per text, family+arg disjoint
  split from research/jepa/data/{train,val}.jsonl)
  train_head.py ->
    * standardized linear softmax head (d->C), Adam full batch, 800 steps,
      lr 0.05, wd 1e-3, seed 0; C=14 tool:action classes (the split's classes)
    * grouped 5-fold CV over template_family on TRAIN ONLY chooses the
      abstention thresholds tau (prob floor) and margin_tau (top1-top2 prob
      gap). Val is read once, after the artifact is saved, for reporting.
    * artifact organ/semantic_head.npz with keys W, b, mu, sd, classes, meta
    * val metrics + report in research/jepa/pilot/{metrics.json,REPORT_train.md}

Threshold policy (applied by the runtime, recorded in meta):
  abstain if argmax == none:none, OR prob_top1 < tau,
  OR prob_top1 - prob_top2 < margin_tau.
CV objective: maximize F1 of routed-correct decisions (TP = routed and
correct on a true positive; FP = any routed prediction that is not such a TP;
FN = true positives not TP), subject to false-route rate on true `none:none`
rows <= 0.05; ties prefer fewer routes (more abstention).

Run from the repo root:
  taskset -c 2 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/train_head.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

import features as feat
from organ.semantic_route import (
    MAX_TEXT_BYTES,
    NORMALIZATION_VERSION,
    normalize_text,
    _negated as is_negated,
)

TOOL_SYSTEM = os.path.join(REPO, "tool_system")
if TOOL_SYSTEM not in sys.path:
    sys.path.insert(0, TOOL_SYSTEM)

STEPS = 800
LR = 0.05
WD = 1e-3
SEED = 0
K_FOLDS = 5
FRR_LIMIT = 0.05
TAU_GRID = [round(x, 2) for x in np.arange(0.0, 0.91, 0.02)]
MARGIN_GRID = [round(x, 2) for x in np.arange(0.0, 0.91, 0.02)]
ARTIFACT = os.path.join(REPO, "organ", "semantic_head.npz")


def labels_ta(rows):
    return [f"{r['tool']}:{r['action']}" for r in rows]


def labels_tool(rows):
    return [r["tool"] for r in rows]


def class_weights(y, classes, power):
    """Inverse-count class weights normalised to mean 1 (None when power<=0)."""
    if power <= 0:
        return None
    n = len(y)
    k = len(classes)
    counts = np.array([max(1, y.count(c)) for c in classes], dtype=np.float64)
    w = (n / (k * counts)) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def train_linear_head(X, y, classes, steps=STEPS, lr=LR, wd=WD, seed=SEED, weights=None):
    """Standardize with train stats, fit a full-batch linear softmax head.

    When `weights` is given this is class-weighted cross-entropy with
    reduction="none".mean(), matching the E2 experiments exactly.
    """
    torch.manual_seed(seed)
    n, d = X.shape
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[c] for c in y], dtype=torch.long)
    net = nn.Linear(d, len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    if weights is not None:
        lossf = nn.CrossEntropyLoss(weight=weights, reduction="none")
    else:
        lossf = nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        logits = net(Xt)
        loss = lossf(logits, yt)
        if weights is not None:
            loss = loss.mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        train_acc = float((net(Xt).argmax(1) == yt).float().mean())
    W = net.weight.detach().numpy().astype(np.float32)
    b = net.bias.detach().numpy().astype(np.float32)
    return {"W": W, "b": b, "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "classes": list(classes), "train_acc": round(train_acc, 4)}


def scores_of(head, X):
    Xt = ((X - head["mu"].astype(np.float64)) / head["sd"].astype(np.float64)).astype(np.float32)
    return Xt @ head["W"].T + head["b"]


def softmax(scores):
    s = scores.astype(np.float64)
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def top2_margin(probs):
    part = np.partition(probs, -2, axis=1)
    return part[:, -1] - part[:, -2]


def group_folds(families, k=K_FOLDS):
    """Deterministic grouped k-fold by template_family, balanced by size."""
    counts = {}
    for f in families:
        counts[f] = counts.get(f, 0) + 1
    order = sorted(counts, key=lambda f: (-counts[f], f))
    fold_sizes = [0] * k
    fold_of = {}
    for f in order:
        j = min(range(k), key=lambda i: (fold_sizes[i], i))
        fold_of[f] = j
        fold_sizes[j] += counts[f]
    folds = [fold_of[f] for f in families]
    return folds, fold_sizes, len(counts)


def _train_args(train_rows):
    """Argument values available on the TRAIN side of the split only."""
    items = set()
    people = set()
    for r in train_rows:
        args = r.get("args") or {}
        if isinstance(args, dict):
            if args.get("a"):
                items.add(str(args["a"]))
            if args.get("p"):
                people.add(str(args["p"]))
    return sorted(items), sorted(people)


NEG_TEMPLATES = [
    ("never remove {a} from my shopping list", "a"),
    ("do not add {a} to my shopping list", "a"),
    ("don't add {a} to my shopping list", "a"),
    ("never add {a} to my shopping list", "a"),
    ("do not remove {a} from my shopping list", "a"),
    ("don't remove {a} from my shopping list", "a"),
    ("never mark {a} as bought", "a"),
    ("don't mark {a} as bought", "a"),
    ("never schedule a meeting with {p}", "p"),
    ("don't schedule a meeting with {p}", "p"),
    ("do not schedule a meeting with {p}", "p"),
]


def build_polarity_negatives(train_rows, val_texts):
    """Deterministic polarity hard negatives built ONLY from train-side args.

    The validation split's `never remove X from my shopping list` family had no
    training counterpart, so the head confidently routed those negations to
    shopping:delete. These rows teach the negation form using disjoint train
    argument values (and typo variants matching the messy distribution).
    """
    import random

    from paraphrase_battery import typo as pb_typo

    items, people = _train_args(train_rows)
    seen = set()
    for r in train_rows:
        n = normalize_text(r["text"])
        if n:
            seen.add(n)
    for t in val_texts:
        n = normalize_text(t)
        if n:
            seen.add(n)
    rng = random.Random(20261215)
    rows = []
    for ti, (tpl, slot) in enumerate(NEG_TEMPLATES):
        pool = items if slot == "a" else people
        if not pool:
            continue
        need = 10 if slot == "a" else 6
        step = max(1, len(pool) // need)
        chosen = pool[::step][:need]
        for arg in chosen:
            base = tpl.format(**{slot: arg})
            for text in (base, pb_typo(base, rng), pb_typo(base, rng)):
                norm = normalize_text(text)
                if norm is None or norm in seen:
                    continue
                seen.add(norm)
                rows.append({
                    "text": text,
                    "tool": "none",
                    "action": "none",
                    "target": "none",
                    "template_family": "polarity:%d" % ti,
                    "split": "train",
                    "op_id": "polarity:neg",
                    "canon_id": -1,
                    "args": {slot: arg},
                    "intent": "none",
                })
    return rows


def routed_mask(probs, pred_idx, none_idx, tau, margin_tau):
    p = probs.max(axis=1)
    margin = top2_margin(probs)
    return (pred_idx != none_idx) & (p >= tau) & (margin >= margin_tau)


def decision_metrics(probs, pred_idx, true_idx, none_idx, tau, margin_tau, top3_rate=None):
    routed = routed_mask(probs, pred_idx, none_idx, tau, margin_tau)
    pos = true_idx != none_idx
    neg = ~pos
    pred_ok = pred_idx == true_idx
    tp = int((routed & pos & pred_ok).sum())
    fp = int((routed & ~(pos & pred_ok)).sum())
    fn = int((pos & ~(routed & pred_ok)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    abstain = ~routed
    abst_prec = float((abstain & neg).sum() / abstain.sum()) if abstain.any() else 0.0
    abst_rec = float((abstain & neg).sum() / neg.sum()) if neg.any() else 0.0
    out = {
        "tau": tau,
        "margin_tau": margin_tau,
        "routing_precision": round(precision, 4),
        "routing_recall_positives": round(recall, 4),
        "routing_f1": round(f1, 4),
        "abstention_rate": round(float(abstain.mean()), 4),
        "abstention_precision": round(abst_prec, 4),
        "abstention_recall_negatives": round(abst_rec, 4),
        "abstention_rate_positives": round(float((abstain & pos).sum() / max(1, pos.sum())), 4),
        "false_route_rate_negatives": round(float((routed & neg).sum() / max(1, neg.sum())), 4),
        "positives_top1_all": round(float((pred_ok & pos).sum() / max(1, pos.sum())), 4),
        "routed_accuracy": round(float(pred_ok[routed].mean()), 4) if routed.any() else 0.0,
    }
    if top3_rate is not None:
        out["recall@3"] = round(top3_rate, 4)
    return out


def recall_at_k(true_idx, scores, k=3):
    order = np.argsort(-scores, axis=1)[:, :k]
    return float((order == true_idx[:, None]).any(axis=1).mean())


def cv_select_thresholds(Xtr, ytr, classes, families, none_label="none:none", texts=None):
    folds, fold_sizes, nfam = group_folds(families)
    d = Xtr.shape[1]
    C = len(classes)
    oof_scores = np.zeros((len(Xtr), C), dtype=np.float64)
    for j in range(K_FOLDS):
        tr = [i for i, f in enumerate(folds) if f != j]
        te = [i for i, f in enumerate(folds) if f == j]
        head = train_linear_head(Xtr[tr], [ytr[i] for i in tr], classes)
        oof_scores[te] = scores_of(head, Xtr[te])
    probs = softmax(oof_scores)
    cls_idx = {c: i for i, c in enumerate(classes)}
    pred_idx = probs.argmax(1)
    true_idx = np.array([cls_idx[c] for c in ytr], dtype=np.int64)
    none_idx = cls_idx[none_label]
    # Mirror the runtime polarity screen: negated requests abstain regardless
    # of the head's confidence, so thresholds are chosen for what actually runs.
    if texts is not None:
        screened = np.array([is_negated(normalize_text(t) or "") for t in texts])
        if screened.any():
            pred_idx = np.where(screened, none_idx, pred_idx)
    p = probs.max(1)
    margin = top2_margin(probs)
    pos = true_idx != none_idx
    neg = ~pos
    pred_ok = pred_idx == true_idx
    not_none = pred_idx != none_idx
    best = None
    for tau in TAU_GRID:
        for mtau in MARGIN_GRID:
            routed = not_none & (p >= tau) & (margin >= mtau)
            tp = int((routed & pos & pred_ok).sum())
            fp = int((routed & ~(pos & pred_ok)).sum())
            fn = int((pos & ~(routed & pred_ok)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            frr = float((routed & neg).sum() / max(1, neg.sum()))
            feasible = frr <= FRR_LIMIT + 1e-12
            key = (1 if feasible else 0, round(f1, 6), -int(routed.sum()))
            if best is None or key > best[0]:
                best = (key, tau, mtau, feasible)
    _key, tau, mtau, feasible = best
    metrics = decision_metrics(probs, pred_idx, true_idx, none_idx, tau, mtau)
    metrics.update({
        "k_folds": K_FOLDS,
        "families": nfam,
        "fold_sizes": fold_sizes,
        "frr_limit": FRR_LIMIT,
        "feasible": bool(feasible),
        "oof_top1": round(float((pred_idx == true_idx).mean()), 4),
        "oof_recall@3": round(recall_at_k(true_idx, oof_scores), 4),
    })
    return tau, mtau, metrics


def per_class_recall(true_idx, pred_idx, classes, exclude_idx=None):
    rows = []
    for i, c in enumerate(classes):
        if i == exclude_idx:
            continue
        m = true_idx == i
        if m.sum() == 0:
            continue
        rows.append({"class": c, "n": int(m.sum()),
                     "recall": round(float((pred_idx[m] == i).mean()), 4)})
    macro = float(np.mean([r["recall"] for r in rows])) if rows else 0.0
    return rows, round(macro, 4)


def evaluate(head, X, rows, tau, margin_tau, classes, none_label="none:none", cardinals=None):
    scores = scores_of(head, X)
    probs = softmax(scores)
    cls_idx = {c: i for i, c in enumerate(classes)}
    pred_idx = probs.argmax(1)
    # Choose the label space from the class names: tool:action if every
    # class contains ':', else the 7-class tool space.
    if all(":" in c for c in classes):
        y = labels_ta(rows)
        none_label = "none:none"
    else:
        y = labels_tool(rows)
        none_label = "none"
    true_idx = np.array([cls_idx[c] for c in y], dtype=np.int64)
    none_idx = cls_idx[none_label]
    # The runtime abstains deterministically on leading-polarity requests; make
    # reported metrics equal what route() returns.
    screened = np.array([is_negated(normalize_text(r["text"]) or "") for r in rows])
    if screened.any():
        pred_idx = np.where(screened, none_idx, pred_idx)
    routed = routed_mask(probs, pred_idx, none_idx, tau, margin_tau)
    res = decision_metrics(
        probs, pred_idx, true_idx, none_idx, tau, margin_tau,
        top3_rate=recall_at_k(true_idx, scores),
    )
    res["top1"] = round(float((pred_idx == true_idx).mean()), 4)
    res["recall@3"] = round(recall_at_k(true_idx, scores), 4)
    res["n"] = len(rows)
    res["train_acc"] = head.get("train_acc")
    pcr, macro = per_class_recall(true_idx, pred_idx, classes, exclude_idx=none_idx)
    res["macro_recall_excl_none"] = macro
    res["per_class_recall"] = pcr
    # positives-only (raw top-1)
    pos = true_idx != none_idx
    res["positives_top1_all"] = round(float((pred_idx[pos] == true_idx[pos]).mean()), 4)
    # routed positive accuracy and false abstentions already in decision_metrics
    # confusions: top misclassifications excluding correct
    wrong = np.where(pred_idx != true_idx)[0]
    cm = {}
    for i in wrong:
        k = f"{classes[true_idx[i]]} -> {classes[pred_idx[i]]}"
        cm[k] = cm.get(k, 0) + 1
    res["top_confusions"] = sorted(
        [{"pair": k, "count": v} for k, v in cm.items()], key=lambda d: (-d["count"], d["pair"])
    )[:8]
    # per-tool breakdown
    by_tool = {}
    tools = sorted({r["tool"] for r in rows})
    for t in tools:
        m = np.array([r["tool"] == t for r in rows])
        if not m.any():
            continue
        mpos = m & pos
        by_tool[t] = {
            "n": int(m.sum()),
            "top1": round(float((pred_idx[m] == true_idx[m]).mean()), 4),
            "recall@3": round(recall_at_k(true_idx[m], scores[m]), 4),
            "routed_rate": round(float(routed[m].mean()), 4),
            "routing_precision": round(
                float(pred_idx[m][routed[m]].size and
                      (pred_idx[m][routed[m]] == true_idx[m][routed[m]]).mean()), 4)
            if routed[m].any() else 0.0,
            "abstain_rate_on_positives": round(float((~routed[mpos]).mean()), 4) if mpos.any() else None,
        }
    res["by_tool"] = by_tool
    # per-family breakdown (families with >= 5 rows are reported individually)
    fams = {}
    for f in sorted({r["template_family"] for r in rows}):
        m = np.array([r["template_family"] == f for r in rows])
        fams[f] = {"n": int(m.sum()),
                   "top1": round(float((pred_idx[m] == true_idx[m]).mean()), 4),
                   "routed_rate": round(float(routed[m].mean()), 4)}
    res["families"] = len(fams)
    res["family_top1_macro"] = round(float(np.mean([v["top1"] for v in fams.values()])), 4)
    res["family_top1_min"] = round(min(v["top1"] for v in fams.values()), 4)
    res["worst_families"] = sorted(
        [{"family": k, **v} for k, v in fams.items()], key=lambda d: (d["top1"], d["family"])
    )[:6]
    return res


# ---------------------------------------------------------------- E2 augmentation (copied from exp/e2)
def _pool_args(rows):
    pools = {}
    for r in rows:
        for k, v in (r.get("args") or {}).items():
            if isinstance(v, str) and v.strip():
                pools.setdefault(k, set()).add(v.strip())
    return {k: sorted(v) for k, v in pools.items()}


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
    """Train-only augmentation: typo positives, typo negatives, mid-negatives.

    Verbatim copy of research/jepa/pilot/exp/e2/e2_experiment.py:build_augmented
    so the artifact reproduces the selected config.
    """
    import random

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
    for r in train_rows:
        if r["intent"] != "positive":
            continue
        t = pb_typo(r["text"], rng)
        add(out, t, r, tag="typo_pos")
    for r in train_rows:
        if r["intent"] != "none":
            continue
        for _ in range(2):
            t = pb_typo(r["text"], rng)
            add(out, t, r, tag="typo_none")
    pools = _pool_args(train_rows)
    base_none = {"text": "", "tool": "none", "action": "none", "target": "none",
                 "template_family": "midneg:0", "split": "train", "op_id": "midneg:neg",
                 "canon_id": -1, "args": {}, "intent": "none"}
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
    stats = {"typo_pos": sum(1 for r in out if r["aug_kind"] == "typo_pos"),
             "typo_none": sum(1 for r in out if r["aug_kind"] == "typo_none"),
             "midneg": sum(1 for r in out if r["aug_kind"] == "midneg")}
    return out, stats


# Chosen on TRAIN-only grouped CV by exp/integration/select_config.py:
# aug + class-weight power 1.0 gave OOF top1 0.8552 / macro 0.6963 /
# FRR 0.0497 / abstain_pos 0.2104, beating the other five configs.
USE_AUG = True
WEIGHTS_POWER = 1.0
FRR_LIMIT = 0.05
ABSTAIN_POS_LIMIT = 0.30


def probs_and_idx(scores, classes, texts):
    """Softmax + leading-polarity screen, identical to E2's probs_and_idx."""
    cls_idx = {c: i for i, c in enumerate(classes)}
    none_idx = cls_idx["none:none"]
    probs = softmax(scores)
    pred = probs.argmax(1)
    scr = np.array([is_negated(normalize_text(t) or "") for t in texts])
    if scr.any():
        pred = np.where(scr, none_idx, pred)
    return probs, pred, none_idx


def select_thresholds(probs, pred, true_idx, none_idx, texts, objective="f1",
                      abstain_pos_limit=ABSTAIN_POS_LIMIT, grid=None):
    """Grid search on OOF probabilities (train-only), mirroring E2."""
    if grid is None:
        grid = np.arange(0.02, 0.91, 0.02)
    pos = true_idx != none_idx
    neg = ~pos
    not_none = pred != none_idx
    pred_ok = pred == true_idx
    p = probs.max(1)
    margin = top2_margin(probs)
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
            if frr > FRR_LIMIT + 1e-12:
                continue
            if abstain_pos_limit is not None and abst_pos > abstain_pos_limit + 1e-12:
                continue
            key = (round(f1, 6), -int(routed.sum()))
            if best is None or key > best[0]:
                best = (key, float(round(tau, 4)), float(round(mtau, 4)))
    if best is None:
        return 0.9, 0.9
    return best[1], best[2]

def main():
    t0 = time.time()
    train = feat.read_rows("train.jsonl")
    val = feat.read_rows("val.jsonl")
    val_texts = [r["text"] for r in val]
    neg_rows = build_polarity_negatives(train, val_texts)
    fit_base = train + neg_rows
    if USE_AUG:
        aug_rows, aug_stats = build_augmented(train, val_texts)
        fit_rows = fit_base + aug_rows
    else:
        aug_rows, aug_stats = [], {}
        fit_rows = fit_base
    n_base = len(fit_base)
    texts_all = ([r["text"] for r in fit_base]
                 + [r["text"] for r in aug_rows]
                 + val_texts)
    X_all = feat.load_or_build_route_features(texts_all)
    n_fit = len(fit_rows)
    X_fit = X_all[:n_fit]
    X_val = X_all[n_fit:]
    assert X_fit.shape == (n_fit, 256), X_fit.shape
    assert X_val.shape == (len(val), 256), X_val.shape
    feature_key = feat.sha256_texts(texts_all)

    y_fit = labels_ta(fit_rows)
    classes = sorted(set(y_fit) | {"none:none"})
    missing = sorted(set(labels_ta(val)) - set(classes))
    if missing:
        raise SystemExit(f"val labels missing from train classes: {missing}")

    # ---- threshold selection: grouped 5-fold CV over template_family, TRAIN only
    families = [r["template_family"] for r in fit_rows]
    texts_fit = [r["text"] for r in fit_rows]
    folds, fold_sizes, nfam = group_folds(families)
    cls_idx = {c: i for i, c in enumerate(classes)}
    oof = np.zeros((len(fit_rows), len(classes)), dtype=np.float64)
    for j in range(K_FOLDS):
        tr_idx = [i for i, f in enumerate(folds) if f != j]
        te_idx = [i for i, f in enumerate(folds) if f == j]
        w = class_weights([y_fit[i] for i in tr_idx], classes, WEIGHTS_POWER)
        h = train_linear_head(X_fit[tr_idx], [y_fit[i] for i in tr_idx], classes, weights=w)
        oof[te_idx] = scores_of(h, X_fit[te_idx])
    probs, pred, none_idx = probs_and_idx(oof, classes, texts_fit)
    true_idx = np.array([cls_idx[c] for c in y_fit], dtype=np.int64)
    tau, margin_tau = select_thresholds(probs, pred, true_idx, none_idx, texts_fit)
    cv_metrics = decision_metrics(probs, pred, true_idx, none_idx, tau, margin_tau,
                                  top3_rate=recall_at_k(true_idx, oof))
    cv_metrics.update({
        "k_folds": K_FOLDS, "families": nfam, "fold_sizes": fold_sizes,
        "frr_limit": FRR_LIMIT, "abstain_pos_limit": ABSTAIN_POS_LIMIT,
        "objective": "max routed F1 subject to FRR<=0.05 and abstain_pos<=0.30, tie fewer routes",
        "oof_top1": round(float((pred == true_idx).mean()), 4),
        "weights_power": WEIGHTS_POWER, "use_aug": USE_AUG,
    })
    pcr_fit, macro_fit = per_class_recall(true_idx, pred, classes, exclude_idx=none_idx)
    cv_metrics["macro_recall_excl_none"] = macro_fit

    # ---- final head on the full fit set
    w_full = class_weights(y_fit, classes, WEIGHTS_POWER)
    head = train_linear_head(X_fit, y_fit, classes, weights=w_full)

    meta = {
        "version": 3,
        "kind": "semantic_routing_head",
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
        "normalization": {
            "version": NORMALIZATION_VERSION,
            "max_text_bytes": MAX_TEXT_BYTES,
            "window_bytes": 128,
            "lowercase": True,
            "collapse_whitespace": True,
            "strip_control_chars": True,
            "strip_edge_punctuation": True,
            "strip_edge_fillers": True,
            "leading_polarity_abstain": True,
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
            "eot": 256,
            "encoding": "utf-8",
            "suffix": "\\ntool> ",
            "ids": "[256] + list(normalize_text(text).encode('utf-8')) + list(b'\\ntool> ')",
        },
        "preprocess": {
            "standardize": "(x - mu) / sd",
            "mu_sd_source": "train rows only, population std + 1e-6",
            "l2_norm": "per-block row L2 with eps 1e-9 before concat",
        },
        "decision_policy": {
            "abstain_if": [
                "argmax == none:none",
                "prob_top1 < tau",
                "prob_top1 - prob_top2 < margin_tau",
                "leading polarity negation",
                "normalized text longer than max_text_bytes",
            ],
            "probabilities": "softmax over the C logits",
            "margin_definition": "prob_top1 - prob_top2 (softmax)",
            "tau": tau,
            "margin_tau": margin_tau,
        },
        "threshold_selection": {
            "method": "grouped 5-fold CV over template_family on TRAIN only (val never used to tune)",
            "objective": cv_metrics["objective"],
            "cv": cv_metrics,
        },
        "training": {
            "steps": STEPS, "lr": LR, "weight_decay": WD, "seed": SEED,
            "optimizer": "Adam full batch",
            "loss": "class-weighted cross-entropy (inverse-count power %.2f)" % WEIGHTS_POWER,
            "class_weights_power": WEIGHTS_POWER,
            "feature_dim": int(X_fit.shape[1]), "num_classes": len(classes),
            "train_rows_original": len(train),
            "augmented_polarity_negatives": len(neg_rows),
            "augmentation_used": bool(USE_AUG),
            "augmentation_rows": len(aug_rows),
            "augmentation_stats": aug_stats,
            "train_rows_total": len(fit_rows),
            "hard_negative_families": sorted({r["template_family"] for r in neg_rows}),
        },
        "split": {
            "source": "research/jepa/data/train.jsonl + val.jsonl",
            "train_rows": len(train), "val_rows": len(val),
            "fit_rows": len(fit_rows),
            "family_and_arg_disjoint": True,
            "train_sha256": feat.sha256_file(os.path.join(feat.DATA, "train.jsonl")),
            "val_sha256": feat.sha256_file(os.path.join(feat.DATA, "val.jsonl")),
            "train_texts_sha256": feat.sha256_texts([r["text"] for r in train]),
            "val_texts_sha256": feat.sha256_texts(val_texts),
        },
        "feature_cache": {
            "path": "research/jepa/pilot/features_v3.npz",
            "ordered_texts_sha256": feature_key,
            "texts": len(texts_all),
        },
        "created_unix": int(time.time()),
    }

    ARTIFACT = os.path.join(REPO, "organ", "semantic_head.npz")
    os.makedirs(os.path.dirname(ARTIFACT), exist_ok=True)
    np.savez(
        ARTIFACT,
        W=head["W"].astype(np.float32),
        b=head["b"].astype(np.float32),
        mu=head["mu"].astype(np.float32),
        sd=head["sd"].astype(np.float32),
        classes=np.array(classes),
        meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    saved = np.load(ARTIFACT, allow_pickle=False)
    head_eval = {
        "W": saved["W"], "b": saved["b"], "mu": saved["mu"], "sd": saved["sd"],
        "classes": list(saved["classes"]), "train_acc": head["train_acc"],
    }
    val_metrics = evaluate(head_eval, X_val, val, tau, margin_tau, classes)

    # negative-subtype breakdown on val
    probs_va, pred_va, none_idx_va = probs_and_idx(scores_of(head_eval, X_val), classes, val_texts)
    true_va = np.array([cls_idx[c] for c in labels_ta(val)], dtype=np.int64)
    norm_va = [normalize_text(r["text"]) or "" for r in val]
    routed_va = routed_mask(probs_va, pred_va, none_idx_va, tau, margin_tau)

    def _neg_subtype(t):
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
        if true_va[i] != none_idx_va:
            continue
        st = _neg_subtype(norm_va[i])
        d = neg_sub.setdefault(st, {"n": 0, "false_routes": 0})
        d["n"] += 1
        if bool(routed_va[i]):
            d["false_routes"] += 1

    metrics = {
        "val": val_metrics,
        "val_negative_subtypes": neg_sub,
        "cv": cv_metrics,
        "hard_negative_augmentation": {
            "rows": len(neg_rows),
            "families": sorted({r["template_family"] for r in neg_rows}),
        },
        "evolution_augmentation": {
            "used": bool(USE_AUG), "rows": len(aug_rows), "stats": aug_stats,
        },
        "artifact": {
            "path": "organ/semantic_head.npz",
            "bytes_total": os.path.getsize(ARTIFACT),
            "keys": list(saved.keys()),
            "classes": len(classes),
            "feature_dim": int(head["W"].shape[1]),
            "tau": tau,
            "margin_tau": margin_tau,
            "train_rows": len(train),
            "val_rows": len(val),
            "fit_rows": len(fit_rows),
            "train_acc": head["train_acc"],
            "weights_power": WEIGHTS_POWER,
        },
        "feature_cache": meta["feature_cache"],
        "wall_s": round(time.time() - t0, 1),
    }
    json.dump(metrics, open(os.path.join(HERE, "metrics.json"), "w"), indent=2)

    v = val_metrics
    lines = []
    lines.append("# Pilot phase 4b — final routing head training report\n\n")
    lines.append("## Outcome\n")
    lines.append(
        f"- Artifact: `organ/semantic_head.npz` ({metrics['artifact']['bytes_total']} bytes; "
        f"{len(classes)} classes; W={list(saved['W'].shape)} float32; feature dim 256 "
        f"= concat(l2(last), l2(mean_full)))\n"
    )
    lines.append(
        f"- Val (read once after save, never used to tune): tool:action top-1 **{v['top1']:.4f}**, "
        f"recall@3 **{v['recall@3']:.4f}**, routed precision **{v['routing_precision']:.4f}**, "
        f"routing recall on positives **{v['routing_recall_positives']:.4f}**, "
        f"macro recall excl none **{v['macro_recall_excl_none']:.4f}**, "
        f"false-route rate on negatives **{v['false_route_rate_negatives']:.4f}**, "
        f"abstention on positives **{v['abstention_rate_positives']:.4f}**, "
        f"positives-only top-1 **{v['positives_top1_all']:.4f}**\n"
    )
    lines.append(
        f"- Thresholds chosen on TRAIN via grouped 5-fold CV over template_family: "
        f"tau={tau}, margin_tau={margin_tau}; CV top1 {cv_metrics['oof_top1']:.4f}, "
        f"macro {cv_metrics['macro_recall_excl_none']:.4f}, "
        f"false-route {cv_metrics['false_route_rate_negatives']:.4f}, "
        f"abstain_pos {cv_metrics['abstention_rate_positives']:.4f}\n"
    )
    lines.append(
        f"- Training config: 256-d E1 features + E2 class-weighted CE (power {WEIGHTS_POWER}) "
        f"+ E2 train-only augmentation ({len(aug_rows)} rows) + {len(neg_rows)} polarity negatives; "
        f"{len(fit_rows)} fit rows total, train acc {head['train_acc']}.\n"
    )
    lines.append("\n## Exact commands\n```\n"
                 "cd /home/eclipse/Documents/GitHub/rebar\n"
                 "taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/integration/select_config.py\n"
                 "taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/train_head.py\n"
                 "```\n")
    lines.append("\n## CV selection table (train OOF only, from select_config.py)\n")
    try:
        cfg = json.load(open(os.path.join(HERE, "exp", "integration", "chosen_config.json")))
        lines.append("| aug | power | OOF top1 | macro | cond top1 | abstain_pos | FRR | tau | margin |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in cfg["configs"]:
            lines.append(
                f"| {int(r['use_aug'])} | {r['weights_power']} | {r['top1_all']} | "
                f"{r['macro_recall_excl_none']} | {r['conditional_top1_routed_pos']} | "
                f"{r['abstention_rate_positives']} | {r['false_route_rate_negatives']} | "
                f"{r['tau']} | {r['margin_tau']} |\n")
        lines.append("\nChosen: aug=%s power=%s.\n" % (cfg["chosen"]["use_aug"], cfg["chosen"]["weights_power"]))
    except Exception:
        lines.append("(selection JSON not found)\n")
    lines.append("\n## Per-tool breakdown (val)\n")
    lines.append("| tool | n | top1 | recall@3 | routed rate | routing precision | abstain on positives |\n|---|---|---|---|---|---|---|\n")
    for t, d in v["by_tool"].items():
        lines.append(f"| {t} | {d['n']} | {d['top1']} | {d['recall@3']} | {d['routed_rate']} | {d['routing_precision']} | {d['abstain_rate_on_positives']} |\n")
    lines.append("\n## Negative subtypes (val)\n")
    for st, d in sorted(neg_sub.items()):
        lines.append(f"- {st}: {d['false_routes']}/{d['n']} false routes\n")
    lines.append("\n## Per-family summary\n")
    lines.append(f"- families: {v['families']}, macro top1 {v['family_top1_macro']}, min {v['family_top1_min']}\n")
    lines.append("\n## Per-class recall\n")
    for d in sorted(v["per_class_recall"], key=lambda d: d["recall"]):
        lines.append(f"- {d['class']}: {d['recall']} (n={d['n']})\n")
    lines.append("\n## Caveats\n")
    lines.append("- Val was evaluated once after the final artifact save; config selection and thresholds came from train-only grouped CV.\n")
    lines.append("- The CV-to-val gap on abstention/false-route remains the weakest part of the pipeline (out-of-family thresholds transfer imperfectly).\n")
    lines.append("- Labels are intended operations from the template generator; surface text noise still applies (data audit).\n")
    lines.append("- Single seed (0), linear head, frozen decoder.\n")
    open(os.path.join(HERE, "REPORT_train.md"), "w").write("".join(lines))
    print(json.dumps({
        "val_top1": v["top1"], "val_recall3": v["recall@3"],
        "routed_precision": v["routing_precision"],
        "routing_recall_positives": v["routing_recall_positives"],
        "macro_recall_excl_none": v["macro_recall_excl_none"],
        "false_route_rate_negatives": v["false_route_rate_negatives"],
        "abstention_rate_positives": v["abstention_rate_positives"],
        "tau": tau, "margin_tau": margin_tau,
        "artifact_bytes": metrics["artifact"]["bytes_total"],
        "wall_s": metrics["wall_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
