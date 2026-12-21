#!/usr/bin/env python3
"""Inject answer-space-completed count candidates into the saved LME MS pool.

Real data
  * rows: /data/agent-work/lme-semantic-results/sem-final.json (the shipped
    arm's saved 500 LongMemEval oracle rows: question, pred, gold, EM,
    per-type split, fused_answer pool),
  * event logs: the exact haystack session documents of each case from
    /data/longmemeval/data/longmemeval_oracle.json.

What is tested (finding 14, falsifiable evidence 3 and 4)
  * enumerate count candidates 0..N from the answer schema,
  * score each candidate with the pairwise-support verifier proxy
    (potion static embeddings, CPU): score(k) = -|k - n_est|, where n_est is
    the number of distinct matching events in the retrieved support set,
  * switch from the saved incumbent answer only on a margin >= m,
  * negative control: the same selector with the candidate scores randomly
    permuted must not raise EM.

No product code is imported for the mechanism; the harness EM function is
imported so the metric matches the saved rows.

Run: python3 lme_inject.py [--tau .35] [--margin 2] [--controls 200]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)

import longmemeval_run as lme  # noqa: E402
from static_embed import StaticEmbedder  # noqa: E402

SAVED = "/data/agent-work/lme-semantic-results/sem-final.json"
DATA = "/data/longmemeval/data/longmemeval_oracle.json"
MAX_COUNT = 12
TAUS = (0.30, 0.35, 0.40, 0.45, 0.50)


def numeric(text):
    if text is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    return float(m.group()) if m else None


def count_like(row):
    fa = (row.get("result") or {}).get("fused_answer") or {}
    return (fa.get("answer_type") == "count" or fa.get("expected") == "count"
            or bool(re.search(r"\bhow many\b|\bnumber of\b", row["question"],
                              re.I)))


def sentences(doc):
    for line in doc.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if 20 <= len(sent) <= 400:
                yield sent


class Row:
    def __init__(self, row, case, embedder):
        self.raw = row
        self.qid = row["qid"]
        self.type = row["type"]
        self.question = row["question"]
        self.gold = row["gold"]
        self.pred = row["pred"]
        self.saved_em = row["em"]
        self.gold_num = numeric(self.gold)
        self.pred_num = numeric(self.pred)
        docs = lme.session_docs(case) if case else []
        self.sents = []
        self.sent_session = []
        for si, doc in enumerate(docs):
            for sent in sentences(doc):
                self.sents.append(sent)
                self.sent_session.append(si)
        self.n_est = {}
        if self.sents:
            qv = embedder.embed(self.question)[0]
            sv = embedder.embed(self.sents)
            sims = sv @ qv
            order = np.argsort(-sims)[:300]
            for tau in TAUS:
                kept = []
                for i in order:
                    if sims[i] < tau:
                        continue
                    if all(float(sv[i] @ sv[j]) < 0.9 for j in kept):
                        kept.append(int(i))
                self.n_est[tau] = len(kept)
                self.n_est[("sess", tau)] = len({self.sent_session[i]
                                                 for i in kept})
        else:
            for tau in TAUS:
                self.n_est[tau] = 0
                self.n_est[("sess", tau)] = 0

    def scores(self, tau, signal="events"):
        n = self.n_est[("sess", tau)] if signal == "sessions" else self.n_est[tau]
        return -np.abs(np.arange(MAX_COUNT + 1, dtype=float) - n)


def em_of(pred, gold):
    return lme.em_f1(pred, [gold])[0]


def evaluate(rows, tau, margin, signal="events", perm=None, rng=None):
    ms = [r for r in rows if r.type == "multi-session"]
    switched = wins = losses = 0
    ems = {}
    for r in ms:
        base = r.saved_em
        em = base
        if r.pred_num is not None and 0 <= r.pred_num <= MAX_COUNT:
            scores = r.scores(tau, signal)
            if perm is not None:
                scores = scores[perm]
            k = int(np.argmax(scores))
            inc = int(round(r.pred_num))
            if scores[k] - scores[inc] >= margin:
                newpred = str(k)
                em = em_of(newpred, r.gold)
                switched += 1
                wins += em > base
                losses += em < base
        ems[r.qid] = em
    per_type = {}
    for r in rows:
        per_type.setdefault(r.type, []).append(ems.get(r.qid, r.saved_em))
    out = {
        "tau": tau, "margin": margin, "signal": signal,
        "ms_em": float(np.mean([ems[r.qid] for r in ms])),
        "overall_em": float(np.mean([ems.get(r.qid, r.saved_em) for r in rows])),
        "per_type": {t: float(np.mean(v)) for t, v in per_type.items()},
        "switched": switched, "wins": wins, "losses": losses,
    }
    return out, ems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--signal", choices=["events", "sessions"],
                    default="sessions")
    ap.add_argument("--controls", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="lme_results.json")
    args = ap.parse_args()

    saved = json.load(open(SAVED, encoding="utf-8"))
    rows_raw = saved["rows"]
    cases = {c["question_id"]: c for c in json.load(open(DATA, encoding="utf-8"))}
    embedder = StaticEmbedder()

    # metric reproduction check (saved EM uses the raw gold, not gold_refs)
    mism = sum(1 for r in rows_raw if em_of(r["pred"], r["gold"]) != r["em"])
    rows = []
    for raw in rows_raw:
        if raw["type"] != "multi-session":
            rows.append(Row(raw, None, embedder))
            continue
        case = cases.get(raw["base_qid"])
        rows.append(Row(raw, case, embedder))
    ms = [r for r in rows if r.type == "multi-session"]
    cl = [r for r in ms if count_like(r.raw)]
    addr = [r for r in cl if r.gold_num is not None and 0 <= r.gold_num <= MAX_COUNT]

    base_ms = float(np.mean([r.saved_em for r in ms]))
    base_overall = float(np.mean([r.saved_em for r in rows]))
    base_type = {}
    for r in rows:
        base_type.setdefault(r.type, []).append(r.saved_em)
    base_type = {t: float(np.mean(v)) for t, v in base_type.items()}

    result = {
        "settings": vars(args),
        "baseline": {"overall_em": base_overall, "ms_em": base_ms,
                     "per_type": base_type,
                     "n_ms": len(ms), "n_count_like_ms": len(cl),
                     "n_addressable_ms": len(addr),
                     "addressable_saved_em": float(np.mean([r.saved_em for r in addr]))},
        "metric_reproduction_mismatches": mism,
        "sweep": [],
        "control": None,
        "oracle": None,
    }

    for signal in ("events", "sessions"):
        for tau in TAUS:
            for margin in (0, 1, 2, 3):
                out, _ = evaluate(rows, tau, margin, signal)
                result["sweep"].append(out)

    # primary configuration
    primary, primary_ems = evaluate(rows, args.tau, args.margin, args.signal)

    # verifier-only accuracy on the addressable MS rows (gold used for scoring)
    if addr:
        tops, pairs = [], []
        for r in addr:
            scores = r.scores(args.tau, args.signal)
            order = list(np.argsort(-scores))
            gold = int(round(r.gold_num))
            tops.append(int(order[0] == gold))
            for k in range(MAX_COUNT + 1):
                if k == gold:
                    continue
                pairs.append(1.0 if scores[gold] > scores[k]
                             else (0.5 if scores[gold] == scores[k] else 0.0))
        result["verifier_only"] = {
            "n": len(addr), "top1": float(np.mean(tops)),
            "pairwise": float(np.mean(pairs)),
            "chance_top1": 1.0 / (MAX_COUNT + 1),
            "prior_top1": None,
        }
        prior_mode = max(set(int(round(r.gold_num)) for r in addr),
                         key=[int(round(r.gold_num)) for r in addr].count)
        result["verifier_only"]["prior_top1"] = float(np.mean(
            [int(round(r.gold_num)) == prior_mode for r in addr]))
        result["verifier_only"]["prior_mode"] = prior_mode

    # negative control: same selector, scores randomly permuted per row
    rng = np.random.default_rng(args.seed)
    controls = []
    for _ in range(args.controls):
        perm = rng.permutation(MAX_COUNT + 1)
        out, _ = evaluate(rows, args.tau, args.margin, args.signal,
                          perm=perm, rng=rng)
        controls.append({"ms_em": out["ms_em"], "switched": out["switched"],
                         "wins": out["wins"], "losses": out["losses"]})
    ctl_ms = np.array([c["ms_em"] for c in controls])
    result["control"] = {
        "n": args.controls, "ms_em_mean": float(ctl_ms.mean()),
        "ms_em_p5": float(np.percentile(ctl_ms, 5)),
        "ms_em_p95": float(np.percentile(ctl_ms, 95)),
        "frac_above_baseline": float(np.mean(ctl_ms > base_ms)),
        "frac_above_primary": float(np.mean(ctl_ms >= primary["ms_em"])),
        "switched_mean": float(np.mean([c["switched"] for c in controls])),
    }

    # oracle ceiling: switch every addressable row to its gold count
    oracle_ems = {r.qid: r.saved_em for r in rows}
    for r in addr:
        oracle_ems[r.qid] = em_of(str(int(round(r.gold_num))), r.gold)
    result["oracle"] = {
        "n": len(addr),
        "ms_em": float(np.mean([oracle_ems[r.qid] for r in ms])),
        "gain_vs_baseline": float(np.mean([oracle_ems[r.qid] for r in ms]) - base_ms),
    }

    result["primary"] = primary
    result["primary_gain_ms"] = primary["ms_em"] - base_ms
    result["primary_gain_overall"] = primary["overall_em"] - base_overall
    json.dump(result, open(args.out, "w", encoding="utf-8"), indent=1)

    print(json.dumps({k: result[k] for k in (
        "baseline", "metric_reproduction_mismatches", "verifier_only",
        "primary", "primary_gain_ms", "primary_gain_overall", "control",
        "oracle")}, indent=1))
    print("sweep (ms_em, sorted):")
    for s in sorted(result["sweep"], key=lambda s: -s["ms_em"])[:8]:
        print(f"  {s['signal']:8s} tau={s['tau']:.2f} m={s['margin']} "
              f"ms_em={s['ms_em']:.4f} sw={s['switched']:3d} "
              f"+{s['wins']}/-{s['losses']}")



if __name__ == "__main__":
    main()
