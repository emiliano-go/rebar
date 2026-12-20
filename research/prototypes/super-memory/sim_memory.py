#!/usr/bin/env python3
"""Four CPU simulations for the super-memory findings.

A. Evidence-admission gates: relevance vs authority vs admissibility vs currency,
   with label noise and coverage accounting.
B. Clock/aspect preservation: flat consolidation vs aspect-and-interval records
   on current-state, duration, count and before/after questions.
C. Plan-compiled execution vs direct reading as the number of required
   conditions grows.
D. Answer-act policy: force-answer vs confidence threshold vs a four-action
   contract (answer / update / clarify / abstain) under two judge regimes.

Deterministic seeds, numpy only, no model, no GPU.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/simulation-results.json")
RNG = np.random.default_rng(20261220)


def flips(x, eps, rng):
    """Flip a boolean array with probability eps."""
    return np.where(rng.random(len(x)) < eps, ~x, x)


# ---------------------------------------------------------------- A: gates
def sim_admission(n=20000, reps=5):
    rows = []
    for eps in (0.0, 0.05, 0.10, 0.20, 0.30):
        acc = {k: [] for k in ("relevance", "authority", "admissibility", "all_gates_fallback", "all_gates_abstain")}
        cov = {k: [] for k in acc}
        gold_kept = []
        for rep in range(reps):
            rng = np.random.default_rng(1000 + rep)
            # gold
            g_rel = rng.beta(5, 2, n)
            g_aut = rng.random(n) < 0.6
            g_adm = rng.random(n) < 0.9
            g_val = rng.random(n) < 0.85
            # nine distractors, one of them "tempting" on a quarter of queries
            best = {"rel": np.zeros(n), "aut": np.zeros(n, bool), "adm": np.zeros(n, bool), "val": np.zeros(n, bool)}
            for _ in range(9):
                rel = rng.beta(2, 5, n)
                aut = rng.random(n) < 0.4
                adm = rng.random(n) < 0.8
                val = rng.random(n) < 0.8
                tempting = rng.random(n) < 0.25
                rel = np.where(tempting, rng.beta(7, 2, n), rel)
                adm = np.where(tempting, rng.random(n) < 0.2, adm)
                val = np.where(tempting, rng.random(n) < 0.3, val)
                aut = np.where(tempting, rng.random(n) < 0.7, aut)
                take = rel > best["rel"]
                best["rel"] = np.where(take, rel, best["rel"])
                best["aut"] = np.where(take, aut, best["aut"])
                best["adm"] = np.where(take, adm, best["adm"])
                best["val"] = np.where(take, val, best["val"])
            # noisy labels for all records
            g_adm_n, g_val_n, g_aut_n = flips(g_adm, eps, rng), flips(g_val, eps, rng), flips(g_aut, eps, rng)
            d_adm_n, d_val_n, d_aut_n = flips(best["adm"], eps, rng), flips(best["val"], eps, rng), flips(best["aut"], eps, rng)

            def pick(gate_gold, gate_dist, fallback):
                cand_gold = gate_gold
                cand_dist = gate_dist
                choose_gold = cand_gold & ((~cand_dist) | (g_rel >= best["rel"]))
                choose_dist = cand_dist & ~choose_gold
                if fallback:
                    none = ~(cand_gold | cand_dist)
                    choose_dist |= none
                return choose_gold, choose_dist

            policies = {
                "relevance": pick(np.ones(n, bool), np.ones(n, bool), True),
                "authority": pick(g_aut_n, d_aut_n, True),
                "admissibility": pick(g_adm_n, d_adm_n, True),
                "all_gates_fallback": pick(g_aut_n & g_adm_n & g_val_n, d_aut_n & d_adm_n & d_val_n, True),
                "all_gates_abstain": pick(g_aut_n & g_adm_n & g_val_n, d_aut_n & d_adm_n & d_val_n, False),
            }
            for k, (cg, cd) in policies.items():
                answered = cg | cd
                correct = cg
                acc[k].append(correct.sum() / max(answered.sum(), 1))
                cov[k].append(answered.mean())
            gold_kept.append((g_aut_n & g_adm_n & g_val_n).mean())
        rows.append({
            "label_noise": eps,
            **{f"{k}_acc": round(float(np.mean(v)), 4) for k, v in acc.items()},
            **{f"{k}_cov": round(float(np.mean(v)), 4) for k, v in cov.items()},
            "gold_retained": round(float(np.mean(gold_kept)), 4),
        })
    return rows


# ------------------------------------------------- B: clock/aspect records
def sim_clocks(reps=40):
    """Writers see the same stream; readers have the same 5% drop / 3% corruption.

    flat: arrival order + latest value only (no event time, aspect or interval).
    no_aspect: event time and interval kept, aspect dropped.
    clock: event time, aspect and interval kept.
    """
    rows = []
    for p_temp in (0.1, 0.3, 0.5):
        for ooo in (0.0, 0.1, 0.3):
            scores = {"flat": [], "no_aspect": [], "clock": []}
            for rep in range(reps):
                rng = np.random.default_rng(2000 + rep)
                nq = 500
                ok = {k: 0 for k in scores}
                for _ in range(nq):
                    n_ev = int(rng.integers(4, 12))
                    t = np.sort(rng.integers(0, 100, n_ev))
                    order = np.arange(n_ev)
                    if rng.random() < ooo:
                        i, j = rng.choice(n_ev, 2, replace=False)
                        order[i], order[j] = order[j], order[i]
                    vals = rng.integers(0, 5, n_ev)
                    aspects = np.where(rng.random(n_ev) < p_temp,
                                       rng.choice(["ongoing", "completed"], n_ev), "standing")
                    end = np.where(aspects == "standing", 10**6, t + rng.integers(1, 30, n_ev))
                    qt = rng.choice(["current", "duration", "count", "before"])
                    T = int(rng.integers(20, 110))

                    # every reader sees the same noisy copy of the records
                    keep = rng.random(n_ev) > 0.05
                    noisy_vals = vals.copy()
                    corrupt = rng.random(n_ev) < 0.03
                    noisy_vals[corrupt] = (noisy_vals[corrupt] + 1) % 5
                    idxs = [i for i in range(n_ev) if t[i] <= T and keep[i]]
                    gold_idxs = [i for i in range(n_ev) if t[i] <= T]
                    if qt == "current":
                        gold = vals[max(gold_idxs, key=lambda i: (t[i], i))] if gold_idxs else -1
                    elif qt == "duration":
                        gold = int(sum(max(0, min(end[i], T) - t[i]) for i in gold_idxs if aspects[i] != "standing"))
                    elif qt == "count":
                        gold = len({vals[i] for i in gold_idxs})
                    else:
                        gold = vals[max(gold_idxs, key=lambda i: (t[i], i))] if gold_idxs else -1

                    # flat reader: only arrival-ordered latest value survives
                    flat_last = None
                    for i in order:
                        if keep[i]:
                            flat_last = noisy_vals[i]
                    if qt == "current" or qt == "before":
                        f_pred = flat_last if flat_last is not None else -1
                    elif qt == "duration":
                        f_pred = 0
                    else:
                        f_pred = len(set(noisy_vals[keep])) if flat_last is not None else 0

                    def structured(use_aspect):
                        if not idxs:
                            return -1
                        if qt == "current":
                            active = [i for i in idxs if (not use_aspect) or aspects[i] == "standing"
                                      or end[i] >= T]
                            pool = active or idxs
                            return noisy_vals[max(pool, key=lambda i: (t[i], i))]
                        if qt == "duration":
                            if not use_aspect:
                                return int(sum(max(0, min(end[i], T) - t[i]) for i in idxs))
                            return int(sum(max(0, min(end[i], T) - t[i]) for i in idxs if aspects[i] != "standing"))
                        if qt == "count":
                            return len({noisy_vals[i] for i in idxs})
                        return noisy_vals[max(idxs, key=lambda i: (t[i], i))]

                    preds = {"flat": f_pred, "no_aspect": structured(False), "clock": structured(True)}
                    for k, v in preds.items():
                        ok[k] += int(v == gold)
                for k in scores:
                    scores[k].append(ok[k] / nq)
            rows.append({"p_temporary": p_temp, "out_of_order": ooo,
                         **{f"{k}_acc": round(float(np.mean(v)), 4) for k, v in scores.items()}})
    return rows


# ------------------------------------------ C: plan execution vs direct read
def sim_plan(reps=30):
    rows = []
    for k in (1, 2, 3, 4, 6):
        for q in (0.75, 0.90, 0.97):
            direct, plan, plan_noval = [], [], []
            for rep in range(reps):
                rng = np.random.default_rng(3000 + rep)
                n = 4000
                # each question has k conditions; direct reader recalls each with p=.85
                recalled = rng.random((n, k)) < 0.85
                all_rec = recalled.all(axis=1)
                # if a condition is missed, direct reader guesses a plausible wrong answer 70% of the time
                direct_correct = all_rec
                direct_wrong = (~all_rec) & (rng.random(n) < 0.7)
                direct.append((direct_correct.mean(), direct_wrong.mean()))
                # plan compiler extracts each condition with accuracy q; validation rejects bad keys
                extracted = rng.random((n, k)) < q
                plan_valid = extracted.all(axis=1)
                plan_correct = plan_valid  # exact executor returns gold when all conditions valid
                plan.append((plan_correct.mean(), 0.0, 1 - plan_valid.mean()))
                # plan without validation: a wrong condition may still match something wrong
                noval_correct = plan_valid
                noval_wrong = (~plan_valid) & (rng.random(n) < 0.3)
                plan_noval.append((noval_correct.mean(), noval_wrong.mean(), 1 - plan_valid.mean()))
            d = np.mean(direct, axis=0); p = np.mean(plan, axis=0); pn = np.mean(plan_noval, axis=0)
            rows.append({"conditions": int(k), "extract_acc": q,
                         "direct_acc": round(float(d[0]), 4), "direct_wrong": round(float(d[1]), 4),
                         "plan_acc": round(float(p[0]), 4), "plan_wrong": round(float(p[1]), 4),
                         "plan_abstain": round(float(p[2]), 4),
                         "plan_noval_acc": round(float(pn[0]), 4), "plan_noval_wrong": round(float(pn[1]), 4)})
    return rows


# ---------------------------------------------------- D: answer-act policy
def sim_actions(reps=200):
    rows = []
    for conflict_rate in (0.05, 0.2, 0.4):
        for judge in ("strict", "lenient"):
            util = {"force": [], "threshold": [], "four_act": []}
            wrong = {k: [] for k in util}
            for rep in range(reps):
                rng = np.random.default_rng(4000 + rep)
                n = 5000
                kind = rng.choice(["answerable", "conflict", "unanswerable"], n,
                                  p=[1 - conflict_rate - 0.1, conflict_rate, 0.1])
                conf = rng.beta(5, 2, n)
                margin = rng.beta(2, 5, n)
                newer = rng.random(n) < 0.5
                base = np.clip(0.4 + 0.5 * conf, 0, 0.97)
                base = np.where(kind == "conflict", 0.15 + 0.35 * margin, base)
                base = np.where(kind == "unanswerable", 0.0, base)
                correct = rng.random(n) < base
                for policy in util:
                    if policy == "force":
                        act = np.full(n, "answer")
                    elif policy == "threshold":
                        act = np.where(conf < 0.45, "abstain", "answer")
                    else:
                        act = np.full(n, "answer")
                        act = np.where((kind == "conflict") & (margin < 0.5), "clarify", act)
                        act = np.where((kind == "conflict") & (margin >= 0.5) & newer, "update", act)
                        act = np.where((kind == "unanswerable") | (conf < 0.3), "abstain", act)
                        act = np.where((conf < 0.45) & (kind == "answerable"), "abstain", act)
                    u = np.zeros(n)
                    if judge == "strict":
                        u = np.where(act == "answer", np.where(correct, 1.0, -1.0), 0.0)
                        u = np.where(act == "update", np.where(correct, 1.0, -1.0), u)
                    else:
                        u = np.where(act == "answer", np.where(correct, 1.0, -1.0), 0.0)
                        u = np.where(act == "update", np.where(correct, 1.0, -1.0), u)
                        u = np.where(act == "clarify", 0.2, u)
                        u = np.where((act == "clarify") & (kind == "conflict"), 0.5, u)
                        u = np.where(act == "abstain", 0.0, u)
                    util[policy].append(u.mean())
                    wrong[policy].append((act == "answer") & ~correct)
            rows.append({"conflict_rate": conflict_rate, "judge": judge,
                         **{f"{k}_utility": round(float(np.mean(v)), 4) for k, v in util.items()},
                         **{f"{k}_wrong": round(float(np.mean(v)), 4) for k, v in wrong.items()}})
    return rows


def main():
    res = {
        "seed": 20261220,
        "admission": sim_admission(),
        "clocks": sim_clocks(),
        "plan": sim_plan(),
        "actions": sim_actions(),
    }
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
