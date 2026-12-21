#!/usr/bin/env python3
"""TSR: typed selectability ranker over saved LME pool rows.  CPU-only.

Reads the full-pool feature cache written by poolgen.py (base or CAP pool) and
answers one question: can a small listwise ranker over certificate features
select the gold/manufactured answer better than the lexical/type rule prior?

Protocol
  * leave-one-type-out (LOTO): train on five question types, score the sixth.
    The evaluation rows are never in the training set.
  * labels: strict answer match (em) or the repo's deterministic conservative
    judge (judge).  Both are reported for both metrics.
  * controls: masked feature groups, case-level heldout split, shuffled
    training labels, and per-feature permutation importance.

No LME test answer is looked up: features come from the question and the
evidence only, and the label is used for training/scoring, never as a feature.

Usage:
  TMPDIR=/data/agent-work/tmp python3 tsr.py --tag base --out tsr_base.json
  TMPDIR=/data/agent-work/tmp python3 tsr.py --tag cap  --out tsr_cap.json
"""
import argparse
import hashlib
import json
import os

import numpy as np

CACHE = os.path.join(os.environ.get("TMPDIR", "/tmp"), "cap-tsr-cache")
POS_WEIGHT = 1.0
LOSS = "listnet"
KS = (1, 3, 5, 10, 25)

LEXICAL = ["prior", "terms", "terms_norm", "length", "form_match"]
CERT = ["op_demand", "authority", "n_ops", "sess_spread", "date_spread",
        "agreement", "recompute", "residual"]
MASKS = {
    "all": [],
    "no_cert": CERT,
    "lexical_only": CERT + ["unit_match", "recency", "is_agg", "view_numeric",
                            "view_temporal", "view_set", "view_version",
                            "view_program", "view_span"],
    "cert_only": LEXICAL + ["unit_match", "recency", "is_agg", "view_numeric",
                            "view_temporal", "view_set", "view_version",
                            "view_program", "view_span"],
    "no_recompute": ["recompute"],
    "no_authority": ["authority"],
    "no_agreement": ["agreement"],
    "no_op_demand": ["op_demand"],
    "cert_shuffled": [],
}


def load(tag):
    z = np.load(os.path.join(CACHE, "pool_%s.npz" % tag))
    meta = json.load(open(os.path.join(CACHE, "pool_%s_meta.json" % tag)))
    data = {k: z[k] for k in z.files}
    return data, meta


def ranks(scores, case_idx, y, n_cases):
    """Rank (1-based) of the first positive candidate in each case."""
    order = np.lexsort((-scores, case_idx))
    ci = case_idx[order]
    yy = y[order]
    first = np.full(n_cases, np.inf)
    starts = np.flatnonzero(np.r_[True, ci[1:] != ci[:-1]])
    ends = np.r_[starts[1:], len(ci)]
    for s, e in zip(starts, ends):
        pos = np.flatnonzero(yy[s:e])
        if len(pos):
            first[ci[s]] = pos[0] + 1
    return first


def summarize(first, cases):
    """r@k, MRR and top-1 over the given case ids."""
    f = first[cases]
    out = {("r@%d" % k): float(np.mean(f <= k)) for k in KS}
    out["mrr"] = float(np.mean(np.where(np.isfinite(f), 1.0 / f, 0.0)))
    out["top1"] = float(np.mean(f <= 1))
    out["any"] = float(np.mean(np.isfinite(f)))
    out["n"] = int(len(cases))
    return out


def sample_groups(X, y, case_idx, cases, rng, max_neg=30, max_pos=20, prior_col=None):
    """Per-case index lists for listwise training.

    Half the negatives come from the top of the rule prior (hard negatives),
    half are uniform, so the ranker must beat the prior instead of learning to
    separate positives from obvious noise.
    """
    groups = []
    for c in cases:
        idx = np.flatnonzero(case_idx == c)
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        if len(pos) > max_pos:
            pos = rng.choice(pos, max_pos, replace=False)
        if prior_col is not None and len(neg) > max_neg:
            hard = neg[np.argsort(-X[neg, prior_col])[:max_neg * 4]]
            n_hard = max_neg // 2
            picked = list(rng.choice(hard, min(n_hard, len(hard)), replace=False))
            rest = np.setdiff1d(neg, picked, assume_unique=False)
            picked += list(rng.choice(rest, min(max_neg - len(picked), len(rest)), replace=False))
            neg = np.asarray(picked)
        else:
            neg = rng.choice(neg, min(max_neg, len(neg)), replace=False)
        groups.append(np.concatenate([pos, neg]))
    return groups


def train_listnet(X, y, groups, epochs=300, lr=0.05, l2=1e-3, pos_weight=1.0):
    """ListNet (softmax cross-entropy per case) with Adam, in numpy."""
    G = np.concatenate(groups)
    case_of = np.concatenate([np.full(len(g), j) for j, g in enumerate(groups)])
    starts = np.r_[0, np.cumsum([len(g) for g in groups])[:-1]]
    XG = X[G]
    yG = y[G].astype(np.float64) * pos_weight
    pos_mass = np.add.reduceat(yG, starts)
    keep = pos_mass > 0
    if not keep.all():
        sel = np.isin(case_of, np.flatnonzero(keep))
        G, XG, yG = G[sel], XG[sel], yG[sel]
        case_of = case_of[sel]
        remap = -np.ones(len(keep), int)
        remap[np.flatnonzero(keep)] = np.arange(keep.sum())
        case_of = remap[case_of]
        starts = np.r_[0, np.cumsum(np.bincount(case_of)[:-1])]
        pos_mass = np.add.reduceat(yG, starts)
    d = X.shape[1]
    w = np.zeros(d)
    b = 0.0
    mw = np.zeros(d); vw = np.zeros(d); mb = 0.0; vb = 0.0
    for t in range(1, epochs + 1):
        s = XG @ w + b
        mx = np.maximum.reduceat(s, starts)
        e = np.exp(s - mx[case_of])
        den = np.add.reduceat(e, starts)
        p = e / den[case_of]
        target = yG / pos_mass[case_of]
        diff = p - target
        g = XG.T @ diff
        gb = diff.sum()
        g = g / len(starts) + l2 * w
        gb = gb / len(starts)
        mw = 0.9 * mw + 0.1 * g
        vw = 0.999 * vw + 0.001 * g * g
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        mh = mw / (1 - 0.9 ** t); vh = vw / (1 - 0.999 ** t)
        bh = mb / (1 - 0.9 ** t); bvh = vb / (1 - 0.999 ** t)
        w -= lr * mh / (np.sqrt(vh) + 1e-8)
        b -= lr * bh / (np.sqrt(bvh) + 1e-8)
    return w, b


def train_pairwise(X, y, groups, epochs=300, lr=0.05, l2=1e-3):
    """RankNet: logistic loss on (positive, negative) pairs, Adam."""
    P, N = [], []
    for g in groups:
        pos = g[y[g] == 1]
        neg = g[y[g] == 0]
        for p in pos:
            for q in neg:
                P.append(p); N.append(q)
    P = np.asarray(P); N = np.asarray(N)
    XP, XN = X[P], X[N]
    d = X.shape[1]
    w = np.zeros(d); b = 0.0
    mw = np.zeros(d); vw = np.zeros(d); mb = 0.0; vb = 0.0
    for t in range(1, epochs + 1):
        delta = XP @ w + b - (XN @ w + b)
        z = 1.0 / (1.0 + np.exp(np.clip(delta, -30, 30)))
        g = -((XP - XN).T @ z) / len(P) + l2 * w
        gb = -z.mean()
        mw = 0.9 * mw + 0.1 * g
        vw = 0.999 * vw + 0.001 * g * g
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def train(X, y, groups, epochs):
    if LOSS == "pairwise":
        return train_pairwise(X, y, groups, epochs)
    return train_listnet(X, y, groups, epochs, pos_weight=POS_WEIGHT)


def evaluate(X, case_idx, y, cases, w, b):
    scores = X @ w + b
    return ranks(scores, case_idx, y, int(case_idx.max()) + 1)


def shuffle_cert_within_case(X, case_idx, meta, rng):
    """Permute the certificate columns across candidates inside each case.

    Destroys the link between a candidate and its own certificate while keeping
    the feature marginals and the pool size; a ranker that still scores the same
    was not reading the certificate.
    """
    Xm = X.copy()
    cols = [meta["features"].index(f) for f in CERT]
    n_cases = int(case_idx.max()) + 1
    for c in range(n_cases):
        idx = np.flatnonzero(case_idx == c)
        perm = rng.permutation(len(idx))
        Xm[np.ix_(idx, cols)] = Xm[np.ix_(idx[perm], cols)]
    return Xm


def loto(X, y, case_idx, type_idx, meta, rng, masks, epochs):
    """Leave-one-type-out training; returns per-mask aggregated results."""
    pri = meta["features"].index("prior")
    types = meta["types"]
    n_cases = len(meta["qids"])
    out = {}
    preds = {}
    X_cert_shuf = None
    for name, drop in masks.items():
        if name == "cert_shuffled":
            if X_cert_shuf is None:
                X_cert_shuf = shuffle_cert_within_case(X, case_idx, meta, rng)
            Xm = X_cert_shuf.copy()
        else:
            Xm = X.copy()
            for f in drop:
                Xm[:, meta["features"].index(f)] = 0.0
        all_first = np.full(n_cases, np.inf)
        per_type = {}
        for ti, t in enumerate(types):
            test_rows = np.flatnonzero(type_idx == ti)
            test_cases = np.unique(case_idx[test_rows])
            train_cases = np.unique(case_idx[type_idx != ti])
            groups = sample_groups(Xm, y, case_idx, train_cases, rng, prior_col=pri)
            if not groups:
                continue
            w, b = train(Xm, y, groups, epochs)
            first = evaluate(Xm, case_idx, y, test_cases, w, b)
            all_first[test_cases] = first[test_cases]
            per_type[t] = summarize(first, test_cases)
        out[name] = summarize(all_first, np.arange(n_cases))
        out[name]["per_type"] = per_type
        preds[name] = all_first
    return out, preds


def heldout(X, y, case_idx, meta, rng, mask_names, epochs, seed=7):
    """Case-level 50/50 heldout split, both directions."""
    pri = meta["features"].index("prior")
    qids = meta["qids"]
    h = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 2 for q in qids])
    out = {}
    for name in mask_names:
        drop = MASKS[name]
        Xm = X.copy()
        for f in drop:
            Xm[:, meta["features"].index(f)] = 0.0
        firsts = []
        for side in (0, 1):
            test_cases = np.flatnonzero(h == side)
            train_cases = np.flatnonzero(h != side)
            groups = sample_groups(Xm, y, case_idx, train_cases, rng, prior_col=pri)
            w, b = train(Xm, y, groups, epochs)
            firsts.append(evaluate(Xm, case_idx, y, test_cases, w, b))
        both = np.concatenate(firsts)
        out[name] = summarize(both, np.arange(len(both)))
        out[name]["split"] = "qid-hash parity, both directions"
    return out


def shuffled_control(X, y, case_idx, type_idx, meta, rng, epochs):
    """Permute positive labels across cases in the training set; expect collapse."""
    pri = meta["features"].index("prior")
    types = meta["types"]
    n_cases = len(meta["qids"])
    all_first = np.full(n_cases, np.inf)
    for ti in range(len(types)):
        test_cases = np.unique(case_idx[type_idx == ti])
        train_cases = np.unique(case_idx[type_idx != ti])
        y_shuf = y.copy()
        # permute the multiset of case label vectors among training cases
        case_labels = [y[case_idx == c].copy() for c in train_cases]
        perm = rng.permutation(len(train_cases))
        for c, p in zip(train_cases, perm):
            idx = np.flatnonzero(case_idx == c)
            src = case_labels[p]
            y_shuf[idx[:len(src)]] = src[:len(idx)]
            if len(src) < len(idx):
                y_shuf[idx[len(src):]] = 0
        groups = sample_groups(X, y_shuf, case_idx, train_cases, rng, prior_col=pri)
        w, b = train(X, y_shuf, groups, epochs)
        first = evaluate(X, case_idx, y, test_cases, w, b)
        all_first[test_cases] = first[test_cases]
    return summarize(all_first, np.arange(n_cases))


def permutation_importance(X, y, case_idx, type_idx, meta, rng, epochs):
    """r@10 drop when one feature column is shuffled on the evaluation rows."""
    pri = meta["features"].index("prior")
    types = meta["types"]
    n_cases = len(meta["qids"])
    feats = meta["features"]
    base = np.full(n_cases, np.inf)
    models = {}
    for ti in range(len(types)):
        train_cases = np.unique(case_idx[type_idx != ti])
        groups = sample_groups(X, y, case_idx, train_cases, rng, prior_col=pri)
        w, b = train(X, y, groups, epochs)
        models[ti] = (w, b)
        test_cases = np.unique(case_idx[type_idx == ti])
        base[test_cases] = evaluate(X, case_idx, y, test_cases, w, b)[test_cases]
    base_r10 = float(np.mean(base <= 10))
    out = {}
    for fi, f in enumerate(feats):
        first = np.full(n_cases, np.inf)
        for ti in range(len(types)):
            w, b = models[ti]
            test_cases = np.unique(case_idx[type_idx == ti])
            Xm = X.copy()
            rng.shuffle(Xm[:, fi])
            first[test_cases] = evaluate(Xm, case_idx, y, test_cases, w, b)[test_cases]
        out[f] = base_r10 - float(np.mean(first <= 10))
    return {"base_r@10": base_r10, "drop": out}


def calibration(X, y, case_idx, type_idx, meta, rng, epochs, n_bins=10):
    """Top-1 precision by score decile (base rate per bin alongside)."""
    pri = meta["features"].index("prior")
    types = meta["types"]
    top_score, top_y, any_y, bins = [], [], [], []
    for ti in range(len(types)):
        train_cases = np.unique(case_idx[type_idx != ti])
        groups = sample_groups(X, y, case_idx, train_cases, rng, prior_col=pri)
        w, b = train(X, y, groups, epochs)
        for c in np.unique(case_idx[type_idx == ti]):
            idx = np.flatnonzero(case_idx == c)
            s = X[idx] @ w + b
            j = idx[int(np.argmax(s))]
            top_score.append(float(s.max()))
            top_y.append(int(y[j]))
            any_y.append(int(y[idx].max()))
    ts = np.array(top_score)
    ty = np.array(top_y)
    ay = np.array(any_y)
    edges = np.quantile(ts, np.linspace(0, 1, n_bins + 1))
    out = []
    for i in range(n_bins):
        m = (ts >= edges[i]) & (ts <= edges[i + 1] if i == n_bins - 1 else ts < edges[i + 1])
        if m.sum() == 0:
            continue
        out.append(dict(decile=i + 1, n=int(m.sum()), precision=float(ty[m].mean()),
                        base_rate=float(ay[m].mean()), mean_score=float(ts[m].mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--label", default="em", choices=("em", "judge"))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--masks", default="all,no_cert,lexical_only,cert_only,no_recompute,no_authority,no_agreement,no_op_demand")
    ap.add_argument("--perm", action="store_true")
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--loss", default="listnet", choices=("listnet", "pairwise"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global POS_WEIGHT, LOSS
    POS_WEIGHT = a.pos_weight
    LOSS = a.loss
    rng = np.random.default_rng(17)
    data, meta = load(a.tag)
    X = data["X"]
    case_idx = data["case_idx"]
    type_idx = data["type_idx"]
    y = data["y_%s" % a.label]
    n_cases = len(meta["qids"])
    mask_names = a.masks.split(",")
    res = dict(tag=a.tag, label=a.label, n_cases=n_cases, n_candidates=int(len(X)),
               features=meta["features"], pos_rate=float(y.mean()), pos_weight=a.pos_weight,
               loss=a.loss)
    # rule-prior baseline straight from the cache (reproduces poolgen r@k)
    prior_first = ranks(X[:, meta["features"].index("prior")], case_idx, y, n_cases)
    res["prior"] = summarize(prior_first, np.arange(n_cases))
    res["prior_per_type"] = {t: summarize(prior_first, np.unique(case_idx[type_idx == ti]))
                             for ti, t in enumerate(meta["types"])}
    res["loto"], _ = loto(X, y, case_idx, type_idx, meta, rng,
                         {m: MASKS[m] for m in mask_names}, a.epochs)
    res["heldout"] = heldout(X, y, case_idx, meta, rng, mask_names, a.epochs)
    res["shuffled"] = shuffled_control(X, y, case_idx, type_idx, meta, rng, a.epochs)
    if a.perm:
        res["permutation"] = permutation_importance(X, y, case_idx, type_idx, meta, rng, a.epochs)
        res["calibration"] = calibration(X, y, case_idx, type_idx, meta, rng, a.epochs)
    text = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(text + "\n")
    # compact table
    print("tag=%s label=%s n=%d cand=%d pos_rate=%.4f" % (a.tag, a.label, n_cases, len(X), y.mean()))
    print("%-14s %6s %6s %6s %6s %6s %6s" % ("variant", "r@1", "r@5", "r@10", "r@25", "mrr", "any"))
    def line(name, r):
        print("%-14s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f"
              % (name, r["r@1"], r["r@5"], r["r@10"], r["r@25"], r["mrr"], r["any"]))
    line("prior", res["prior"])
    for m, r in res["loto"].items():
        line("loto:" + m, r)
    for m, r in res["heldout"].items():
        line("held:" + m, r)
    line("shuffled", res["shuffled"])
    print("per-type r@10 (LOTO, all features):")
    for t, r in res["loto"]["all"]["per_type"].items():
        print("  %-28s n=%3d r@10=%.3f r@25=%.3f any=%.3f" % (t, r["n"], r["r@10"], r["r@25"], r["any"]))


if __name__ == "__main__":
    main()
