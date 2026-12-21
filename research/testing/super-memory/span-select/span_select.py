#!/usr/bin/env python3
"""Span selection on the gold-in-store subset: exact-copy candidates + logistic selector.

Gold-blind candidate extraction, 5-fold CV, fallback to the saved prediction.
See PRE-REGISTRATION.md.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, os.path.join(HERE, "..", "dyn-engram"))

import longmemeval_run as L  # noqa: E402
import lme_judge as J  # noqa: E402
from dyn_engram import read_store, tokenize  # noqa: E402

DATA = "/data/agent-work/lme-semantic-results/sem-final.json"
OUT = os.path.join(HERE, "results.json")
STOP = set("""a an the and or but if then else of to in on at for with by from as is are was were be been
it its this that these those i me my we our you your he she they them his her their do does did have has
had not no yes so just very can could would should will may might must about into over under again more
most less least what which who whom whose when where why how many much long old new first last next
other same such own only also there here than too s t""".split())
NUM = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
          "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
          "eighty ninety hundred thousand million days day weeks week months month years year hours "
          "hour minutes minute ago".split())


def qshape(q):
    q = q.lower()
    if any(w in NUM for w in q.split()) or "how many" in q or "how much" in q or "how long" in q:
        return "num"
    return "ent"


def row_candidates(text, toks, question):
    words = [t[0] for t in toks]
    n = len(words)
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    q = [w for w in (m.group(0).lower() for m in __import__("re").finditer(r"[A-Za-z0-9]+", question))
         if w not in STOP and len(w) > 1]
    qset = set(q)
    idf = {w: math.log(1.0 + n / (1.0 + freq.get(w, 0))) for w in qset}
    W, stride = 32, 16
    wins = []
    for s in range(0, max(1, n - W + 1), stride):
        score = sum(idf[w] for w in qset.intersection(words[s:s + W]))
        if score > 0:
            wins.append((score, s))
    wins.sort(reverse=True)
    wins = wins[:4]
    shape = qshape(question)
    anchor = wins[0][1] + W // 2 if wins else 0
    seen = set()
    feats, spans = [], []
    for wscore, s in wins:
        for i in range(s, min(s + W, n)):
            if words[i] in STOP:
                continue
            for k in range(1, 9):
                j = i + k
                if j > n or j > s + W or words[j - 1] in STOP:
                    continue
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                st = text[toks[i][1]:toks[j - 1][2]].strip()
                if not st:
                    continue
                cap = st[0].isupper()
                dig = any(ch.isdigit() for ch in st)
                match = (1 if (shape == "num" and (dig or words[i] in NUM))
                         else 1 if (shape == "ent" and cap) else 0)
                ov = sum(idf.get(w, 0.0) for w in set(words[i:j]) if w in qset)
                feats.append([k, ov, wscore, -abs(i - anchor) / 100.0, match,
                              int(cap), int(dig)])
                spans.append((i, j, st))
    return np.array(feats, dtype=np.float64), spans


def fit_logistic(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.hstack([np.ones((len(Z), 1)), Z])
    w = np.zeros(Z.shape[1])
    reg = np.eye(Z.shape[1]) * lam
    reg[0, 0] = 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        H = (Z.T * (p * (1 - p))) @ Z + reg
        g = Z.T @ (p - y) + reg @ w
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w, mu, sd


def predict(w, mu, sd, X):
    Z = (X - mu) / sd
    Z = np.hstack([np.ones((len(Z), 1)), Z])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))


def main():
    rows = [r for r in json.load(open(DATA))["rows"] if not r["abst"]]
    data = []
    for r in rows:
        text = read_store(r["index"])
        toks = tokenize(text)
        gold = L.norm(r["gold"])
        store_norm = " ".join(L.norm(text).split())
        if not gold or gold not in store_norm:
            continue
        X, spans = row_candidates(text, toks, str(r["question"]))
        if len(spans) == 0:
            continue
        y = np.array([1 if L.norm(s[2]) == gold else 0 for s in spans])
        data.append({"row": r, "X": X, "y": y, "spans": spans,
                     "base_em": int(r["em"]), "base_pred": r["pred"]})
    n = len(data)
    res = {"n": n, "candidate_recall": float(np.mean([1 if d["y"].any() else 0 for d in data])),
           "mean_candidates": float(np.mean([len(d["y"]) for d in data]))}
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    fold = np.zeros(n, dtype=int)
    fold[order] = np.arange(n) % 5
    pred_em = np.zeros(n, dtype=int)
    pred_override = np.zeros(n, dtype=int)
    prob_max = np.zeros(n)
    for f in range(5):
        tr = [i for i in range(n) if fold[i] != f]
        te = [i for i in range(n) if fold[i] == f]
        X = np.vstack([data[i]["X"] for i in tr])
        y = np.concatenate([data[i]["y"] for i in tr])
        w, mu, sd = fit_logistic(X, y)
        # tau: maximise EM with fallback on training rows
        taus = np.linspace(0.05, 0.95, 19)
        best = (-1, 0.5)
        for tau in taus:
            hit = 0
            for i in tr:
                p = predict(w, mu, sd, data[i]["X"])
                j = int(np.argmax(p))
                top = p[j] >= tau
                hit += int((data[i]["y"][j] if top else data[i]["base_em"]))
            if hit / len(tr) > best[0]:
                best = (hit / len(tr), tau)
        tau = best[1]
        for i in te:
            p = predict(w, mu, sd, data[i]["X"])
            j = int(np.argmax(p))
            prob_max[i] = p[j]
            pred_em[i] = int(data[i]["y"][j])
            if p[j] >= tau:
                pred_override[i] = int(data[i]["y"][j])
                data[i]["override"] = True
                data[i]["top_span"] = data[i]["spans"][j][2]
            else:
                pred_override[i] = data[i]["base_em"]
                data[i]["override"] = False
                data[i]["top_span"] = None
    res.update({
        "subset_base_em": float(np.mean([d["base_em"] for d in data])),
        "selector_top1_em": float(pred_em.mean()),
        "override_em_subset": float(pred_override.mean()),
        "coverage_override": float(np.mean([d["override"] for d in data])),
    })
    base_correct = sum(r["em"] for r in rows)
    sub_correct = sum(pred_override)
    orig_sub = sum(d["base_em"] for d in data)
    res["overall_base_em"] = base_correct / len(rows)
    res["overall_override_em"] = (base_correct - orig_sub + sub_correct) / len(rows)

    # local judge on the rows whose prediction changed, combined with saved labels
    backend = J.make_backend("local")
    harness = J.JudgeHarness(backend)
    changed = [d for d in data if d["override"]]
    to_judge = []
    for d in changed:
        r = dict(d["row"])
        r["pred"] = d["top_span"]
        to_judge.append(r)
    judged, jsum = J.judge_rows(to_judge, harness)
    saved_correct = sum(1 for r in rows if r.get("judge_label"))
    changed_orig = sum(1 for d in changed if d["row"].get("judge_label"))
    res["judge_base"] = saved_correct / len(rows)
    res["judge_override"] = (saved_correct - changed_orig + jsum["answerable"]["correct"]) / len(rows)
    res["answered_base"] = sum(1 for r in rows if str(r["pred"]).strip())
    res["answered_override"] = res["answered_base"] + sum(
        1 for d in changed if not str(d["row"]["pred"]).strip())
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
