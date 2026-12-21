#!/usr/bin/env python3
"""Shortlist reranker over saved LME pool rows.  CPU-only, numpy only.

Question: the certificate TSR ranker reaches r@25 .268 but r@1 .066.  Does a
second-stage pairwise reranker over a shortlist (top-K by certificate TSR or by
the rule prior) improve the top of the ranking?

Protocol
  * stage 1 (shortlist): top-K per case by a first-stage score.
      cert  - certificate-only listwise TSR, trained leave-one-type-out (LOTO)
      prior - the rule prior column, no training
    Every case gets an out-of-fold stage-1 score, so a training case's
    shortlist never comes from a model that saw its own type's labels.
  * stage 2 (rerank): RankNet (pairwise logistic loss) over the shortlist.
    Candidate features include shortlist-relative ("cross") features: rank and
    margin under the stage-1 score, per-feature rank / z-score / distance to the
    shortlist maximum, counts of shortlist members that dominate on a
    certificate field, and stage-1-rank interactions.
  * labels: strict answer match (em) or the repo's deterministic conservative
    judge (judge), used for training in LOTO folds and for evaluation; never
    as a feature, never looked up from the dataset answer text.
  * r@k counts the first positive over the FULL pool (a positive outside the
    shortlist is unreachable, so r@K <= shortlist recall).  The shortlist
    ceiling is reported next to every run.
  * controls: shuffled training labels, certificate columns shuffled within
    case, raw-features-only and cross-features-only ablations, a label-free
    certificate-dominance reranker, and a case-level heldout split.

No LME test-time lookup, no scorer edit, no model server, no GPU.

Usage:
  TMPDIR=/data/agent-work/tmp python3 rerank.py --tag base --label em \
      --stage1 cert --ks 10,25,50 --out rr_base_em_cert.json
"""
import argparse
import hashlib
import json
import os

import numpy as np

CACHE = os.path.join(os.environ.get("TMPDIR", "/tmp"), "cap-tsr-cache")
KS = (1, 3, 5, 10, 25)
EPOCHS = 300
SEED = 17

LEXICAL = ["prior", "terms", "terms_norm", "length", "form_match"]
CERT = ["op_demand", "authority", "n_ops", "sess_spread", "date_spread",
        "agreement", "recompute", "residual"]
VIEWS = ["view_numeric", "view_temporal", "view_set", "view_version",
         "view_program", "view_span"]
CERT_ONLY_DROP = LEXICAL + ["unit_match", "recency", "is_agg"] + VIEWS
CORE = ["authority", "op_demand", "agreement", "form_match", "sess_spread",
        "date_spread", "n_ops", "residual", "recompute", "prior",
        "terms_norm", "length", "unit_match", "recency"]


# ---------------------------------------------------------------- data / util

def load(tag):
    z = np.load(os.path.join(CACHE, "pool_%s.npz" % tag))
    meta = json.load(open(os.path.join(CACHE, "pool_%s_meta.json" % tag)))
    return {k: z[k] for k in z.files}, meta


def ranks(scores, case_idx, y, n_cases):
    """Rank (1-based) of the first reachable positive candidate in each case.

    Candidates with a non-finite score (outside the shortlist) are unreachable
    and never counted, so r@k is capped by the shortlist recall for every k.
    """
    order = np.lexsort((-scores, case_idx))
    ci = case_idx[order]
    yy = y[order]
    ss = scores[order]
    first = np.full(n_cases, np.inf)
    starts = np.flatnonzero(np.r_[True, ci[1:] != ci[:-1]])
    ends = np.r_[starts[1:], len(ci)]
    for s, e in zip(starts, ends):
        pos = np.flatnonzero((yy[s:e] > 0) & np.isfinite(ss[s:e]))
        if len(pos):
            first[ci[s]] = pos[0] + 1
    return first


def summarize(first, cases):
    f = first[cases]
    out = {("r@%d" % k): float(np.mean(f <= k)) for k in KS}
    out["mrr"] = float(np.mean(np.where(np.isfinite(f), 1.0 / f, 0.0)))
    out["top1"] = float(np.mean(f <= 1))
    out["any"] = float(np.mean(np.isfinite(f)))
    out["n"] = int(len(cases))
    return out


def sample_groups(X, y, case_idx, cases, rng, max_neg=30, max_pos=20,
                  prior_col=None):
    """Per-case index lists for listwise training (same sampler as cap-tsr)."""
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
            picked = list(rng.choice(hard, min(n_hard, len(hard)),
                                     replace=False))
            rest = np.setdiff1d(neg, picked, assume_unique=False)
            picked += list(rng.choice(rest, min(max_neg - len(picked),
                                                len(rest)), replace=False))
            neg = np.asarray(picked)
        else:
            neg = rng.choice(neg, min(max_neg, len(neg)), replace=False)
        groups.append(np.concatenate([pos, neg]))
    return groups


def train_listnet(X, y, groups, epochs=EPOCHS, lr=0.05, l2=1e-3):
    """ListNet (softmax cross-entropy per case) with Adam, in numpy."""
    G = np.concatenate(groups)
    case_of = np.concatenate([np.full(len(g), j) for j, g in enumerate(groups)])
    starts = np.r_[0, np.cumsum([len(g) for g in groups])[:-1]]
    XG = X[G]
    yG = y[G].astype(np.float64)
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


def train_pairwise(X, y_rows, groups, epochs=EPOCHS, lr=0.05, l2=1e-3):
    """RankNet: logistic loss on (positive, negative) pairs, Adam.

    groups is a list of (positive_rows, negative_rows) index arrays into X;
    y_rows is aligned with the rows of X (the shortlist block), not the pool.
    """
    P, N = [], []
    for pos, neg in groups:
        P.append(np.repeat(pos, len(neg)))
        N.append(np.tile(neg, len(pos)))
    if not P:
        return np.zeros(X.shape[1]), 0.0
    P = np.concatenate(P); N = np.concatenate(N)
    D = (X[P] - X[N]).astype(np.float32)
    d = X.shape[1]
    w = np.zeros(d, np.float32); b = 0.0
    mw = np.zeros(d, np.float32); vw = np.zeros(d, np.float32)
    mb = 0.0; vb = 0.0
    for t in range(1, epochs + 1):
        delta = D @ w
        z = 1.0 / (1.0 + np.exp(np.clip(delta, -30, 30)))
        g = -(D.T @ z) / len(P) + l2 * w
        gb = -z.mean()
        mw = 0.9 * mw + 0.1 * g
        vw = 0.999 * vw + 0.001 * g * g
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w.astype(np.float64), b


# ------------------------------------------------------------ stage 1 / shortlist

def mask_columns(meta, drop):
    return [i for i, f in enumerate(meta["features"]) if f not in drop]


def stage1_oof(X, y, case_idx, type_idx, n_types, epochs=EPOCHS):
    """Out-of-fold certificate-TSR score: LOTO listwise training."""
    scores = np.full(len(X), -np.inf)
    for t in range(n_types):
        rng = np.random.default_rng(SEED + t)
        train_cases = np.unique(case_idx[type_idx != t])
        groups = sample_groups(X, y, case_idx, train_cases, rng)
        w, b = train_listnet(X, y, groups, epochs)
        test = type_idx == t
        scores[test] = X[test] @ w + b
    return scores


def topk_lists(scores, case_idx, K, n_cases):
    lists = []
    for c in range(n_cases):
        idx = np.flatnonzero(case_idx == c)
        order = np.argsort(-scores[idx], kind="stable")
        lists.append(idx[order[:K]])
    return lists


# --------------------------------------------------------------- stage 2 features

def rank_pct(v):
    order = np.argsort(-v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    return r / max(len(v) - 1, 1)


def cross_features(X, idx, s1, fi, feats):
    """Shortlist-relative features for the candidates in idx."""
    Xs = X[idx]
    n = len(idx)
    s = s1[idx]
    order = np.argsort(-s, kind="stable")
    rank_i = np.empty(n, int)
    rank_i[order] = np.arange(n)
    rank = rank_i / max(n - 1, 1)
    out = {}
    out["s1_z"] = (s - s.mean()) / (s.std() + 1e-9)
    out["s1_rank"] = rank / max(n - 1, 1)
    out["s1_top1"] = (rank == 0).astype(float)
    out["s1_top3"] = (rank < 3).astype(float)
    out["s1_margin_top"] = s - s.max()
    nxt = np.r_[s[order][1:], s.min()]
    out["s1_margin_next"] = s - nxt[rank_i]
    out["s1_margin_med"] = s - np.median(s)
    for f in CORE:
        v = Xs[:, fi[f]]
        out[f + "_rank"] = rank_pct(v)
        out[f + "_z"] = (v - v.mean()) / (v.std() + 1e-9)
        out[f + "_maxdiff"] = v - v.max()
        out[f + "_ismax"] = (v == v.max()).astype(float)
    for f in ["authority", "op_demand", "agreement"]:
        v = Xs[:, fi[f]]
        out[f + "_n_higher"] = np.array([(v > v[i]).sum()
                                         for i in range(n)]) / max(n - 1, 1)
        out[f + "_x_top"] = v * (1.0 - rank / max(n - 1, 1))
    return out


def build_block(X, lists, s1, fi, feats, cross=True, raw=True, extra=None):
    """Stack shortlist rows; returns (F, case_of, row_of_case, cand_idx)."""
    blocks, cases, rows, cands = [], [], [], []
    for c, idx in enumerate(lists):
        n = len(idx)
        parts = []
        if raw:
            parts.append(X[idx])
        if cross:
            cf = cross_features(X, idx, s1, fi, feats)
            if extra is not None:
                cf.update(extra(X, idx, s1, fi, feats))
            names = list(cf.keys())
            parts.append(np.column_stack([cf[k] for k in names]))
        blocks.append(np.concatenate(parts, axis=1))
        cases.append(np.full(n, c))
        rows.append(np.arange(n))
        cands.append(idx)
    return (np.concatenate(blocks).astype(np.float64),
            np.concatenate(cases), np.concatenate(rows),
            np.concatenate(cands))


def pair_groups(block_case, y_rows, cases, rng, max_pairs=400):
    """(positive, negative) row-index groups for pairwise training, per case."""
    groups = []
    for c in cases:
        rows = np.flatnonzero(block_case == c)
        yy = y_rows[rows]
        pos = rows[yy == 1]
        neg = rows[yy == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        if len(pos) * len(neg) > max_pairs:
            keep = max(1, max_pairs // len(pos))
            neg = rng.choice(neg, keep, replace=False)
        groups.append((pos, neg))
    return groups


def hard_groups(block_case, y_rows, s1_rows, cases, rng, top=5, max_pairs=400):
    """Focused pairwise groups: negatives near the top of the shortlist.

    Each case pairs its positives with the top-`top` stage-1 negatives plus the
    negatives ranked above any positive, i.e. the candidates that actually cause
    a top-1 miss, instead of every easy negative in the shortlist.
    """
    groups = []
    for c in cases:
        rows = np.flatnonzero(block_case == c)
        yy = y_rows[rows]
        ss = s1_rows
        pos = rows[yy == 1]
        neg = rows[yy == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        hard = neg[np.argsort(-ss[neg], kind="stable")[:top]]
        for p in pos[:10]:
            above = neg[ss[neg] > ss[p]]
            if len(above):
                hard = np.concatenate([hard, above])
        hard = np.unique(hard)
        if len(hard) == 0:
            continue
        if len(pos) * len(hard) > max_pairs:
            keep = max(1, max_pairs // len(pos))
            hard = rng.choice(hard, keep, replace=False)
        groups.append((pos, hard))
    return groups


def rerank_scores(block, w, b):
    return block @ w + b


def final_first(scores_short, cand, case_idx, y, n_cases):
    """Place shortlist scores back into the full pool and rank."""
    full = np.full(len(case_idx), -np.inf)
    full[cand] = scores_short
    return ranks(full, case_idx, y, n_cases)


def evaluate_variant(block, block_case, cand, case_idx, y, n_cases, cases,
                     w, b):
    s = rerank_scores(block, w, b)
    first = final_first(s, cand, case_idx, y, n_cases)
    return summarize(first, cases), first


def standardize(F, train_rows):
    mu = F[train_rows].mean(0)
    sd = F[train_rows].std(0) + 1e-9
    return (F - mu) / sd


# --------------------------------------------------------------------- controls

def shuffle_labels(y, case_idx, train_cases, rng):
    """Permute the multiset of case label vectors among training cases."""
    ys = y.copy()
    case_labels = [y[case_idx == c].copy() for c in train_cases]
    perm = rng.permutation(len(train_cases))
    for c, p in zip(train_cases, perm):
        idx = np.flatnonzero(case_idx == c)
        src = case_labels[p]
        ys[idx[:len(src)]] = src[:len(idx)]
        if len(src) < len(idx):
            ys[idx[len(src):]] = 0
    return ys


def cert_shuffle_lists(X, lists, fi, rng):
    """Permute certificate columns across shortlist members, per case."""
    Xm = X.copy()
    cols = [fi[f] for f in CERT]
    for idx in lists:
        perm = rng.permutation(len(idx))
        Xm[np.ix_(idx, cols)] = Xm[np.ix_(idx[perm], cols)]
    return Xm


# ------------------------------------------------------------------- calibration

def calibration(scores, case_idx, y, cases, n_bins=10):
    """Top-1 precision by score decile over the given cases."""
    ts, ty, ay = [], [], []
    for c in cases:
        idx = np.flatnonzero(case_idx == c)
        if len(idx) == 0:
            continue
        j = idx[np.argmax(scores[idx])]
        if not np.isfinite(scores[j]):
            continue
        ts.append(float(scores[j]))
        ty.append(int(y[j]))
        ay.append(int(y[idx].max()))
    ts = np.array(ts); ty = np.array(ty); ay = np.array(ay)
    if len(ts) == 0 or ts.std() == 0:
        return []
    edges = np.quantile(ts, np.linspace(0, 1, n_bins + 1))
    out = []
    for i in range(n_bins):
        m = (ts >= edges[i]) & ((ts <= edges[i + 1]) if i == n_bins - 1
                               else (ts < edges[i + 1]))
        if m.sum() == 0:
            continue
        out.append(dict(decile=i + 1, n=int(m.sum()),
                        precision=float(ty[m].mean()),
                        base_rate=float(ay[m].mean()),
                        mean_score=float(ts[m].mean())))
    return out


# ------------------------------------------------------------------------ driver

def run(tag, label, stage1, ks, heldout_k, out_path):
    data, meta = load(tag)
    X = data["X"].astype(np.float64)
    case_idx = data["case_idx"].astype(np.int64)
    type_idx = data["type_idx"].astype(np.int64)
    y = data["y_%s" % label].astype(np.float64)
    n_cases = len(meta["qids"])
    types = meta["types"]
    feats = meta["features"]
    fi = {f: i for i, f in enumerate(feats)}
    n_types = len(types)
    rng = np.random.default_rng(SEED)

    # stage 1
    if stage1 == "cert":
        keep = mask_columns(meta, CERT_ONLY_DROP)
        Xs = np.zeros_like(X)
        Xs[:, keep] = X[:, keep]
        s1 = stage1_oof(Xs, y, case_idx, type_idx, n_types)
    elif stage1 == "prior":
        s1 = X[:, fi["prior"]].copy()
    else:
        raise SystemExit("bad stage1")
    s1_first = ranks(s1, case_idx, y, n_cases)

    res = dict(tag=tag, label=label, stage1=stage1, Ks=ks,
               n_cases=n_cases, n_candidates=int(len(X)),
               features=feats, pos_rate=float(y.mean()))
    res["stage1_rk"] = summarize(s1_first, np.arange(n_cases))
    res["stage1_per_type"] = {
        t: summarize(s1_first, np.unique(case_idx[type_idx == ti]))
        for ti, t in enumerate(types)}

    for K in ks:
        lists = topk_lists(s1, case_idx, K, n_cases)
        in_list = np.zeros(n_cases, bool)
        for c, idx in enumerate(lists):
            in_list[c] = y[idx].max() > 0
        ceiling = float(in_list.mean())
        rk = {}
        rk["stage1"] = res["stage1_rk"].copy()
        rk["ceiling"] = dict(any=ceiling, n=n_cases)
        variants = {}

        for name in ["raw_pair", "cross_pair", "cross_raw_pair",
                     "cross_raw_hard", "cross_raw_shuf",
                     "cross_raw_certshuf"]:
            cross = name != "raw_pair"
            raw = name != "cross_pair"
            shuf = name == "cross_raw_shuf"
            cshuf = name == "cross_raw_certshuf"
            hard = name == "cross_raw_hard"
            first_all = np.full(n_cases, np.inf)
            first_h = np.full(n_cases, np.inf)
            calib_scores = np.full(len(X), -np.inf)
            for ti, t in enumerate(types):
                test_cases = np.unique(case_idx[type_idx == ti])
                train_cases = np.unique(case_idx[type_idx != ti])
                Xuse = cert_shuffle_lists(X, lists, fi, rng) if cshuf else X
                F, bc, _, cand = build_block(Xuse, lists, s1, fi, feats,
                                             cross=cross, raw=raw)
                ytr = (shuffle_labels(y, case_idx, train_cases, rng)
                       if shuf else y)
                y_rows = ytr[cand]
                rng2 = np.random.default_rng(SEED + 100 + ti)
                if hard:
                    groups = hard_groups(bc, y_rows, s1[cand], train_cases,
                                         rng2)
                else:
                    groups = pair_groups(bc, y_rows, train_cases, rng2)
                if not groups:
                    continue
                train_rows = np.unique(np.concatenate(
                    [np.concatenate(g) for g in groups]))
                Z = standardize(F, train_rows)
                w, b = train_pairwise(Z, y_rows, groups)
                s = Z @ w + b
                test_rows = np.isin(bc, test_cases)
                first = final_first(s[test_rows], cand[test_rows],
                                    case_idx, y, n_cases)
                first_all[test_cases] = first[test_cases]
                calib_scores[cand[test_rows]] = s[test_rows]
            variants[name] = summarize(first_all, np.arange(n_cases))
            variants[name]["per_type"] = {
                t: summarize(first_all, np.unique(case_idx[type_idx == ti]))
                for ti, t in enumerate(types)}
            if K == heldout_k:
                variants[name]["calibration"] = calibration(
                    calib_scores, case_idx, y, np.arange(n_cases))
        # label-free certificate dominance: fixed weights, no training
        dom_w = np.zeros(len(feats))
        dom_w[fi["authority"]] = 1.0
        dom_w[fi["agreement"]] = 0.5
        dom_w[fi["op_demand"]] = 0.5
        dom_w[fi["recompute"]] = 0.25
        dom_w[fi["form_match"]] = 0.25
        dom_w[fi["residual"]] = -0.5
        s_dom = X @ dom_w
        short = np.concatenate(lists)
        variants["label_free"] = summarize(
            final_first(s_dom[short], short, case_idx, y, n_cases),
            np.arange(n_cases))
        rk["variants"] = variants
        res["K%d" % K] = rk

    # heldout split for the primary K
    K = heldout_k
    lists = topk_lists(s1, case_idx, K, n_cases)
    h = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 2
                  for q in meta["qids"]])
    res["heldout_K%d" % K] = {}
    for name in ["raw_pair", "cross_pair", "cross_raw_pair",
                 "cross_raw_shuf"]:
        cross = name != "raw_pair"
        raw = name != "cross_pair"
        shuf = name == "cross_raw_shuf"
        firsts = []
        for side in (0, 1):
            test_cases = np.flatnonzero(h == side)
            train_cases = np.flatnonzero(h != side)
            F, bc, _, cand = build_block(X, lists, s1, fi, feats,
                                         cross=cross, raw=raw)
            ytr = (shuffle_labels(y, case_idx, train_cases, rng)
                   if shuf else y)
            y_rows = ytr[cand]
            rng2 = np.random.default_rng(SEED + 200 + side)
            groups = pair_groups(bc, y_rows, train_cases, rng2)
            if not groups:
                continue
            train_rows = np.unique(np.concatenate(
                [np.concatenate(g) for g in groups]))
            Z = standardize(F, train_rows)
            w, b = train_pairwise(Z, y_rows, groups)
            s = Z @ w + b
            test_rows = np.isin(bc, test_cases)
            first = final_first(s[test_rows], cand[test_rows],
                                case_idx, y, n_cases)
            firsts.append(first[test_cases])
        both = np.concatenate(firsts)
        res["heldout_K%d" % K][name] = summarize(both, np.arange(len(both)))

    text = json.dumps(res, indent=1)
    if out_path:
        open(out_path, "w").write(text + "\n")
    # compact table
    print("tag=%s label=%s stage1=%s n=%d cand=%d pos_rate=%.4f"
          % (tag, label, stage1, n_cases, len(X), y.mean()))
    print("%-8s %-18s %6s %6s %6s %6s %6s %6s"
          % ("K", "variant", "r@1", "r@3", "r@5", "r@10", "r@25", "mrr"))
    for K in ks:
        rk = res["K%d" % K]
        for name, r in [("stage1", rk["stage1"])] + list(rk["variants"].items()):
            print("%-8d %-18s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f"
                  % (K, name, r["r@1"], r["r@3"], r["r@5"], r["r@10"],
                     r["r@25"], r["mrr"]))
        print("%-8d %-18s any=%.3f" % (K, "shortlist_ceiling",
                                      rk["ceiling"]["any"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--label", default="em", choices=("em", "judge"))
    ap.add_argument("--stage1", default="cert", choices=("cert", "prior"))
    ap.add_argument("--ks", default="10,25,50")
    ap.add_argument("--heldout-k", type=int, default=25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.tag, a.label, a.stage1, [int(k) for k in a.ks.split(",")],
        a.heldout_k, a.out)


if __name__ == "__main__":
    main()
