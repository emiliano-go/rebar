#!/usr/bin/env python3
"""Judge calibration: local lexical proxy vs independent LLM judge.

Saved rows only, CPU arithmetic.  See PRE-REGISTRATION.md for the gates.
"""
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))

from lme_equivalence_tiers import equivalence  # noqa: E402

PAIRED = os.path.join(REPO, "research", "lme_llm_judge", "results_pass1.json")
FULL_SEM = "/data/agent-work/lme-semantic-results/sem-final.json"
FULL_QA = os.path.join(REPO, "research", "lme_llm_judge",
                      "qa_bench_main_full_local.json")
OUT = os.path.join(HERE, "results.json")
Z = 1.959963984540054


# ---------------------------------------------------------------- stats
def wilson(k, n, z=Z):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def kappa(pairs):
    n = len(pairs)
    a = sum(1 for x, y in pairs if x == y) / n
    px = sum(1 for x, _ in pairs if x) / n
    py = sum(1 for _, y in pairs if y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (a - pe) / (1 - pe)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pct(v, q):
    return float(np.percentile(v, q))


# ---------------------------------------------------------------- data
def tier_of(row):
    got = equivalence(row.get("pred"), row.get("gold"))
    t = got["tier"] if isinstance(got, dict) else got
    if t == "T1-exact":
        tier = "T0"
    elif t == "T2-canonical":
        tier = "T1"
    else:
        tier = "T3"
    if tier == "T3" and row.get("indep_label") == "yes":
        tier = "T2"
    return tier


def load():
    paired = json.load(open(PAIRED))["rows"]
    paired = [r for r in paired if not r["abst"]]
    for r in paired:
        r["y_local"] = 1 if r["local_label"] == "yes" else 0
        r["y_indep"] = 1 if r["indep_label"] == "yes" else 0
        r["tier"] = tier_of(r)
        r["y_tier"] = 1 if r["tier"] in ("T0", "T1", "T2") else 0
    fulls = {}
    for name, path in (("sem_final", FULL_SEM), ("qa_bench", FULL_QA)):
        rows = json.load(open(path))["rows"]
        rows = [r for r in rows if not r.get("abst")]
        fulls[name] = {
            "n": len(rows),
            "local_yes": sum(1 for r in rows if r.get("judge_label")),
            "types": [r.get("type") for r in rows],
        }
    return paired, fulls


# ---------------------------------------------------------------- CV
def folds_by_type(rows, k=5, seed=0):
    rng = random.Random(seed)
    fold = [0] * len(rows)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["type"], []).append(i)
    for t, idx in sorted(by.items()):
        idx = idx[:]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            fold[i] = j % k
    return fold


def fit_tau(train):
    best = (None, -1)
    for tau in [x / 100 for x in range(5, 91, 5)]:
        acc = sum(1 for r in train
                  if (r["y_local"] or r["f1"] >= tau) == r["y_indep"]) / len(train)
        if acc > best[1] + 1e-12:
            best = (tau, acc)
    return best[0]


def fit_logistic(train):
    X = np.array([[1.0, r["f1"], float(r["em"])] for r in train])
    y = np.array([r["y_indep"] for r in train], dtype=float)
    lam = 1.0
    reg = np.eye(3) * lam
    reg[0, 0] = 0.0
    try:
        w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    except np.linalg.LinAlgError:
        w = np.array([0.0, 0.0, 0.0])
    return w


def predict_logistic(w, r):
    z = w[0] + w[1] * r["f1"] + w[2] * r["em"]
    return 1 if z >= 0.5 else 0


def cv(rows, fold):
    n = len(rows)
    oof = {k: [0] * n for k in ("C0", "C1", "C2")}
    for f in sorted(set(fold)):
        train = [rows[i] for i in range(n) if fold[i] != f]
        tau = fit_tau(train)
        w = fit_logistic(train)
        for i in range(n):
            if fold[i] != f:
                continue
            r = rows[i]
            oof["C0"][i] = r["y_local"]
            oof["C1"][i] = 1 if (r["y_local"] or r["f1"] >= tau) else 0
            oof["C2"][i] = predict_logistic(w, r)
    y = [r["y_indep"] for r in rows]
    acc = {k: sum(a == b for a, b in zip(v, y)) / n for k, v in oof.items()}
    return oof, acc, y


def loto(rows, mode):
    pred = []
    for t in sorted(set(r["type"] for r in rows)):
        train = [r for r in rows if r["type"] != t]
        test = [r for r in rows if r["type"] == t]
        tau = fit_tau(train)
        w = fit_logistic(train)
        for r in test:
            if mode == "C1":
                pred.append((r["type"], 1 if (r["y_local"] or r["f1"] >= tau) else 0,
                             r["y_indep"], tau))
            else:
                pred.append((r["type"], predict_logistic(w, r), r["y_indep"], None))
    return pred


def boot_diff(oof, y, a, b, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    yy = np.array(y)
    aa = np.array(oof[a])
    bb = np.array(oof[b])
    out = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        out.append((aa[idx] == yy[idx]).mean() - (bb[idx] == yy[idx]).mean())
    return [pct(out, 2.5), pct(out, 50), pct(out, 97.5)]


# ---------------------------------------------------------------- main
def main():
    paired, fulls = load()
    n = len(paired)
    res = {"n_answerable": n}

    # 1 same-row
    kl = sum(r["y_local"] for r in paired)
    ki = sum(r["y_indep"] for r in paired)
    kt = sum(r["y_tier"] for r in paired)
    res["same_row"] = {
        "local": kl / n, "local_wilson": wilson(kl, n),
        "indep": ki / n, "indep_wilson": wilson(ki, n),
        "tiered": kt / n, "tiered_wilson": wilson(kt, n),
        "kappa_local_indep": kappa([(r["y_local"], r["y_indep"]) for r in paired]),
    }
    b = sum(1 for r in paired if r["y_local"] and not r["y_indep"])
    c = sum(1 for r in paired if not r["y_local"] and r["y_indep"])
    res["same_row"]["discordant_local_yes_indep_no"] = b
    res["same_row"]["discordant_local_no_indep_yes"] = c
    res["same_row"]["mcnemar_exact_p"] = mcnemar_exact(b, c)

    # 2 decomposition
    sem = fulls["sem_final"]
    qa = fulls["qa_bench"]
    p_sem = sem["local_yes"] / sem["n"]
    p_qa = qa["local_yes"] / qa["n"]
    res["decomposition"] = {
        "headline": kt / n - p_sem,
        "judge_disagreement": ki / n - kl / n,
        "tier_aggregation": (kt - ki) / n,
        "composition_vs_sem_final": kl / n - p_sem,
        "composition_vs_qa_bench": kl / n - p_qa,
        "full_sem_final": p_sem, "full_qa_bench": p_qa,
    }
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        s = [paired[i] for i in idx]
        boots.append(sum(r["y_indep"] for r in s) / n - sum(r["y_local"] for r in s) / n)
    res["decomposition"]["judge_disagreement_ci"] = [pct(boots, 2.5), pct(boots, 97.5)]

    # 3 error profile
    def profile(rs):
        tp = sum(1 for r in rs if r["y_local"] and r["y_indep"])
        fp = sum(1 for r in rs if r["y_local"] and not r["y_indep"])
        fn = sum(1 for r in rs if not r["y_local"] and r["y_indep"])
        tn = sum(1 for r in rs if not r["y_local"] and not r["y_indep"])
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "sensitivity_wilson": wilson(tp, tp + fn),
            "specificity": tn / (tn + fp) if tn + fp else None,
            "specificity_wilson": wilson(tn, tn + fp),
            "ppv": tp / (tp + fp) if tp + fp else None,
            "ppv_wilson": wilson(tp, tp + fp),
            "npv": tn / (tn + fn) if tn + fn else None,
            "npv_wilson": wilson(tn, tn + fn),
        }
    res["profile"] = profile(paired)
    res["profile_by_type"] = {
        t: profile([r for r in paired if r["type"] == t])
        for t in sorted(set(r["type"] for r in paired))
    }

    # 4 calibration
    fold = folds_by_type(paired)
    oof, acc, y = cv(paired, fold)
    res["cv"] = {
        "folds": {k: v for k, v in enumerate(fold)},
        "accuracy": acc,
        "C1_minus_C0": boot_diff(oof, y, "C1", "C0"),
        "C2_minus_C0": boot_diff(oof, y, "C2", "C0"),
        "C1_minus_C2": boot_diff(oof, y, "C1", "C2"),
    }
    loto_out = {}
    for mode in ("C1", "C2"):
        pr = loto(paired, mode)
        loto_out[mode] = {
            "accuracy": sum(1 for _, p, t, _ in pr if p == t) / len(pr),
            "per_type": {
                tt: {
                    "n": sum(1 for x in pr if x[0] == tt),
                    "acc": sum(1 for x in pr if x[0] == tt and x[1] == x[2]) /
                           max(1, sum(1 for x in pr if x[0] == tt)),
                } for tt in sorted(set(x[0] for x in pr))
            },
        }
    res["loto"] = loto_out

    # 5 corrected estimate
    tpr = res["profile"]["tp"] / (res["profile"]["tp"] + res["profile"]["fn"])
    fpr = res["profile"]["fp"] / (res["profile"]["fp"] + res["profile"]["tn"])
    corr = {"tpr": tpr, "fpr": fpr}
    for name, p_obs, k, nn in (("sem_final", p_sem, sem["local_yes"], sem["n"]),
                              ("qa_bench", p_qa, qa["local_yes"], qa["n"])):
        theta = (p_obs - fpr) / (tpr - fpr)
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)
        vals = []
        for _ in range(2000):
            idx = rng1.integers(0, n, n)
            s = [paired[i] for i in idx]
            tp = sum(1 for r in s if r["y_local"] and r["y_indep"])
            fn = sum(1 for r in s if not r["y_local"] and r["y_indep"])
            fp = sum(1 for r in s if r["y_local"] and not r["y_indep"])
            tn = sum(1 for r in s if not r["y_local"] and not r["y_indep"])
            tt = tp / (tp + fn) if tp + fn else float("nan")
            ff = fp / (fp + tn) if fp + tn else float("nan")
            pp = rng2.binomial(nn, p_obs) / nn
            if tt != ff and not math.isnan(tt) and not math.isnan(ff):
                vals.append((pp - ff) / (tt - ff))
        corr[name] = {
            "observed": p_obs, "corrected": theta,
            "ci": [pct(vals, 2.5), pct(vals, 97.5)],
        }
    res["corrected"] = corr

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
