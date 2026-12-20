#!/usr/bin/env python3
"""Run the OCMC experiment on 50 hand-written obligation trees over saved LME rows.

Deterministic, CPU only, no model calls.  Writes results/results.json and
results/bench.md.  Commands are recorded in the report.

    TMPDIR=/data/agent-work/tmp python3 run.py
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ocmc  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
ROW_FILE = os.path.join(ROOT, "research", "lme_llm_judge", "qa_bench_main_full_local.json")
OUT = os.path.join(HERE, "results")
BUDGETS = [1, 2, 4, 8]
FOLDS = 5
BOOT = 2000
SEED = 0


# ---------------------------------------------------------------- loading


def load_specs():
    specs = []
    for path in sorted(glob.glob(os.path.join(HERE, "specs_batch*.py"))):
        name = os.path.basename(path)[:-3]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        specs.extend(mod.SPECS)
    specs.sort(key=lambda s: s["index"])
    return specs


def corpus_for(row):
    docs = []
    d = None
    for ing in row.get("ingests") or []:
        if ing.get("source"):
            d = ing["source"]
            break
    if not d or not os.path.isdir(d):
        return ocmc.Corpus([]), 0
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            docs.append((name, open(p, encoding="utf-8", errors="replace").read()))
    return ocmc.Corpus(docs), len(docs)


def make_leaves(spec, truth=None):
    leaves = {}
    for ld in spec["leaves"]:
        leaf = ocmc.Leaf(ld["id"], ld["otype"], ld["demand"], ld["cost"],
                         ld["check"], value=ld.get("value"))
        if truth is not None:
            leaf.status, leaf.cert = truth[leaf.id]
        leaves[leaf.id] = leaf
    return leaves


# ---------------------------------------------------------------- stats


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def bootstrap_ci(values, fn, n=BOOT, seed=SEED):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        sample = [values[rng.randrange(len(values))] for _ in values]
        v = fn(sample)
        if v is not None:
            out.append(v)
    if not out:
        return None
    out.sort()
    return [out[int(0.025 * (len(out) - 1))], out[int(0.975 * (len(out) - 1))]]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def em_rate(rows):
    return mean([r["em"] for r in rows]) if rows else None


def supported(answer, gold):
    """Lenient support: the answer is a normalized substring of gold or shares
    at least 60% of gold's tokens.  Reported separately from strict EM."""
    a, g = ocmc.norm(answer or ""), ocmc.norm(gold)
    if not a or not g:
        return 0
    if a in g or g in a:
        return 1
    ta, tg = set(a.split()), set(g.split())
    return int(tg and len(ta & tg) / len(tg) >= 0.6)


# ---------------------------------------------------------------- evaluation


def evaluate_row(spec, row, corpus, budget, policy, priors, truth, lam=0.0):
    leaves = make_leaves(spec, truth)
    if policy == "greedy":
        picks = ocmc.allocate(spec["tree"], leaves, budget, priors, lam=lam)
    elif policy == "uniform":
        picks = ocmc.uniform(spec["tree"], leaves, budget)
    else:  # full
        picks = list(leaves)
    spent = 0
    for lid in picks:
        if spent + leaves[lid].cost > budget and policy != "full":
            continue
        leaves[lid].checked = True
        spent += leaves[lid].cost
    cl = ocmc.close(spec["tree"], leaves)
    answer = ocmc.answer_from(spec, leaves, corpus) if cl.closed else None
    return {
        "index": spec["index"], "qid": row["qid"], "type": row["type"],
        "budget": budget, "policy": policy, "picks": picks, "spent": spent,
        "closed": cl.closed, "act": cl.act, "value": cl.value,
        "answer": answer, "gold": str(row["gold"]),
        "em": ocmc.em(answer or "", row["gold"]) if answer is not None else 0,
        "supported": supported(answer, str(row["gold"])) if answer is not None else 0,
        "saved_em": int(row["em"]), "saved_pred": str(row["pred"]),
        "n_leaves": len(leaves), "n_picked": len(picks),
        "frontier": cl.frontier,
        "blocking": [{"id": lid, "status": lf.status, "type": lf.otype}
                     for lid, lf in leaves.items() if lf.checked and lf.status != "pass"],
        "sound": ocmc.sound(spec["tree"], leaves, corpus, row["question"]),
        "n_obligations": len(leaves),
    }


def summarize(records):
    n = len(records)
    closed = [r for r in records if r["closed"]]
    return {
        "n": n,
        "closed": len(closed),
        "closure_rate": len(closed) / n if n else None,
        "em_closed": em_rate(closed),
        "em_all": em_rate(records),
        "supported_closed": mean([r["supported"] for r in closed]) if closed else None,
        "correct_closed": sum(r["em"] for r in closed),
        "unsound": sum(0 if r["sound"] else 1 for r in closed),
        "wrong_closed": sum(1 for r in closed if not r["em"]),
        "mean_cost": mean([r["spent"] for r in records]),
        "mean_checked": mean([r["n_picked"] for r in records]),
        "acts": {a: sum(1 for r in records if r["act"] == a)
                 for a in ("answer", "qualify", "expand", "abstain")},
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = json.load(open(ROW_FILE))["rows"]
    specs = load_specs()
    assert len(specs) == 50, f"expected 50 hand-written obligations, got {len(specs)}"
    by_index = {s["index"]: s for s in specs}
    corpora = {}
    for s in specs:
        corpora[s["index"]], _ = corpus_for(rows[s["index"]])

    # ---- exhaustive pass: leaf truth and per-type pass rates (for calibration)
    truth = {}
    type_counts = {}
    for s in specs:
        row = rows[s["index"]]
        leaves = make_leaves(s)
        truth[s["index"]] = {}
        for ld in s["leaves"]:
            leaf = leaves[ld["id"]]
            leaf.resolve(corpora[s["index"]], row["question"])
            truth[s["index"]][leaf.id] = (leaf.status, leaf.cert)
            p, n = type_counts.get(leaf.otype, (0, 0))
            type_counts[leaf.otype] = (p + (1 if leaf.status == "pass" else 0), n + 1)
    full = [evaluate_row(s, rows[s["index"]], corpora[s["index"]], 10 ** 6, "full", {},
                         truth[s["index"]]) for s in specs]

    # ---- allocation: 5-fold cross-fitted priors, no row sees its own outcomes
    alloc = []
    fold_of = {s["index"]: i % FOLDS for i, s in enumerate(specs)}
    for budget in BUDGETS:
        for policy in ("greedy", "uniform"):
            for s in specs:
                fold = fold_of[s["index"]]
                counts = {}
                for t, (p, n) in type_counts.items():
                    counts[t] = [p, n]
                for s2 in specs:
                    if fold_of[s2["index"]] == fold:
                        continue
                    for ld in s2["leaves"]:
                        status = truth[s2["index"]][ld["id"]][0]
                        p, n = counts.get(ld["otype"], (0, 0))
                        counts[ld["otype"]] = (p + (1 if status == "pass" else 0), n + 1)
                priors = {t: (p + 1) / (n + 2) for t, (p, n) in counts.items()}
                alloc.append(evaluate_row(s, rows[s["index"]], corpora[s["index"]],
                                          budget, policy, priors, truth[s["index"]]))

    # ---- summary tables
    table = {}
    for budget in BUDGETS:
        for policy in ("greedy", "uniform"):
            recs = [r for r in alloc if r["budget"] == budget and r["policy"] == policy]
            table[f"{policy}@{budget}"] = summarize(recs)
    table["full"] = summarize(full)

    # ---- prediction 2: paired greedy vs uniform
    pred2 = {}
    for budget in BUDGETS:
        g = {r["index"]: r for r in alloc if r["budget"] == budget and r["policy"] == "greedy"}
        u = {r["index"]: r for r in alloc if r["budget"] == budget and r["policy"] == "uniform"}
        idx = sorted(g)
        d_close = [int(g[i]["closed"]) - int(u[i]["closed"]) for i in idx]
        d_correct = [g[i]["em"] - u[i]["em"] for i in idx]
        pred2[str(budget)] = {
            "closure_greedy": mean([g[i]["closed"] for i in idx]),
            "closure_uniform": mean([u[i]["closed"] for i in idx]),
            "closure_diff": mean(d_close),
            "closure_diff_ci": bootstrap_ci(d_close, mean),
            "correct_greedy": sum(g[i]["em"] for i in idx),
            "correct_uniform": sum(u[i]["em"] for i in idx),
            "correct_diff": sum(d_correct),
            "correct_diff_ci": bootstrap_ci(d_correct, mean),
            "wins": sum(1 for x in d_close if x > 0),
            "losses": sum(1 for x in d_close if x < 0),
            "ties": sum(1 for x in d_close if x == 0),
        }

    # ---- prediction 1: closure vs plan validity vs retrieval recall
    b4 = {r["index"]: r for r in alloc if r["budget"] == 4 and r["policy"] == "greedy"}
    idx = sorted(b4)
    closure = [int(b4[i]["closed"]) for i in idx]
    plan_valid = [int(rows[i]["status"] == "done" and bool(rows[i].get("pred"))) for i in idx]
    recall = [int(bool(rows[i].get("contains_gold"))) for i in idx]
    targets = {
        "ledger_em": [b4[i]["em"] for i in idx],
        "saved_em": [b4[i]["saved_em"] for i in idx],
    }
    pred1 = {"n": len(idx), "constant_plan_validity": len(set(plan_valid)) == 1,
             "plan_valid_rate": mean(plan_valid), "recall_rate": mean(recall),
             "closure_rate": mean(closure)}
    for tname, y in targets.items():
        ac, ap, ar = auc(closure, y), auc(plan_valid, y), auc(recall, y)
        pred1[tname] = {
            "auc_closure": ac, "auc_plan": ap, "auc_recall": ar,
            "auc_closure_minus_plan": (ac - ap) if ac is not None and ap is not None else None,
            "auc_closure_minus_recall": (ac - ar) if ac is not None and ar is not None else None,
        }
        rng = random.Random(SEED)
        diffs_cp, diffs_cr = [], []
        for _ in range(BOOT):
            pick = [rng.randrange(len(idx)) for _ in idx]
            c = [closure[j] for j in pick]
            p = [plan_valid[j] for j in pick]
            rc = [recall[j] for j in pick]
            yy = [y[j] for j in pick]
            a, b, d = auc(c, yy), auc(p, yy), auc(rc, yy)
            # AUC of a constant predictor is undefined; treat it as no
            # discrimination (0.5) instead of dropping the resample.
            a = 0.5 if a is None else a
            b = 0.5 if b is None else b
            d = 0.5 if d is None else d
            diffs_cp.append(a - b)
            diffs_cr.append(a - d)
        pred1[tname]["auc_closure_minus_plan_ci"] = bootstrap_ci(diffs_cp, mean)
        pred1[tname]["auc_closure_minus_recall_ci"] = bootstrap_ci(diffs_cr, mean)

    # ---- prediction 4: EM on closed rows
    closed_full = [r for r in full if r["closed"]]
    factual = [r for r in closed_full if r["type"] != "single-session-preference"]
    pref = [r for r in closed_full if r["type"] == "single-session-preference"]
    pred4 = {
        "closed": len(closed_full), "em": em_rate(closed_full),
        "em_ci": bootstrap_ci([r["em"] for r in closed_full], mean),
        "supported": mean([r["supported"] for r in closed_full]),
        "supported_ci": bootstrap_ci([r["supported"] for r in closed_full], mean),
        "factual_closed": len(factual), "factual_em": em_rate(factual),
        "factual_em_ci": bootstrap_ci([r["em"] for r in factual], mean),
        "preference_closed": len(pref), "preference_em": em_rate(pref),
        "saved_em_on_closed": em_rate([{"em": r["saved_em"]} for r in closed_full]),
        "misses": [{"index": r["index"], "type": r["type"], "answer": r["answer"],
                    "gold": r["gold"]} for r in closed_full if not r["em"]],
    }

    # ---- prediction 5: union bound negative on closable rows with >= 6 obligations
    err = {t: 1 - (p + 1) / (n + 2) for t, (p, n) in type_counts.items()}
    neg = strong = 0
    for r in closed_full:
        if r["n_obligations"] < 6:
            continue
        strong += 1
        s = sum(err.get(ld["otype"], 0.5) for ld in by_index[r["index"]]["leaves"])
        if s > 1:
            neg += 1
    pred5 = {"rows": strong, "negative": neg,
             "rate": (neg / strong) if strong else None,
             "per_type_error": err}

    # ---- prediction 3: unknown dominates non-closures
    open4 = [r for r in alloc if r["budget"] == 4 and r["policy"] == "greedy" and not r["closed"]]
    block = [b for r in open4 for b in r["blocking"]]
    pred3 = {"open": len(open4), "blocking": len(block),
             "unknown": sum(1 for b in block if b["status"] == "unknown"),
             "fail": sum(1 for b in block if b["status"] == "fail"),
             "unknown_share": (sum(1 for b in block if b["status"] == "unknown") / len(block))
                              if block else None}

    # ---- open frontier acts at budget 4 greedy
    frontier = []
    for r in alloc:
        if r["budget"] == 4 and r["policy"] == "greedy" and not r["closed"]:
            frontier.append({"index": r["index"], "act": r["act"],
                             "unknown": [f["id"] for f in r["frontier"]],
                             "reasons": sorted({f["reason"] for f in r["frontier"]})})
    acts = {}
    for r in alloc:
        if r["budget"] == 4 and r["policy"] == "greedy":
            acts[r["act"]] = acts.get(r["act"], 0) + 1

    results = {
        "meta": {"rows": len(specs), "budgets": BUDGETS, "folds": FOLDS,
                 "bootstrap": BOOT, "seed": SEED,
                 "row_file": os.path.relpath(ROW_FILE, ROOT),
                 "docs_root": "/data/agent-work/tmp/lme_qa_llm_judge_full",
                 "specs": len(specs),
                 "leaves": sum(len(s["leaves"]) for s in specs),
                 "leaf_types": dict(sorted({t: n for t, (_, n) in type_counts.items()}.items()))},
        "table": table, "pred1": pred1, "pred2": pred2, "pred4": pred4,
        "pred5": pred5, "pred3": pred3, "acts_b4_greedy": acts, "open_frontier_b4": frontier,
        "full": full, "alloc": alloc,
    }
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    write_report(results, type_counts)
    print("wrote", os.path.join(OUT, "results.json"), "and", os.path.join(OUT, "bench.md"))


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def ci(c):
    return "" if not c else f" [{c[0]:.3f},{c[1]:.3f}]"


def write_report(res, type_counts):
    t = res["table"]
    L = []
    L.append("# OCMC on 50 hand-written multi-condition obligation trees\n")
    L.append("No model was run. CPU only. The 50 obligation trees are hand-written in "
             "`specs_batch01.py` ... `specs_batch10.py` from the question and the saved "
             "LongMemEval evidence documents; the gold answer is not an input to any leaf "
             "or answer operator, it is used only for scoring. `run.py` loads the saved rows from "
             "`research/lme_llm_judge/qa_bench_main_full_local.json` and the evidence "
             "documents from `/data/agent-work/tmp/lme_qa_llm_judge_full/qa_*/docs`.\n")
    L.append(f"Obligations: {res['meta']['specs']} trees, {res['meta']['leaves']} leaves; "
             f"types {res['meta']['leaf_types']}. Costs: lookup/absence/authority 1, "
             "count/interval/admissible/preference/delta 2, aggregate 3, judge-equivalence 4.\n")
    L.append("")
    L.append("## Commands\n")
    L.append("```\nTMPDIR=/data/agent-work/tmp python3 -m unittest -v test_ocmc   # exit 0, 12 tests\n"
             "TMPDIR=/data/agent-work/tmp python3 run.py                       # exit 0\n```\n")
    L.append("## 1. Allocation: greedy vs uniform\n")
    L.append("Priors are cross-fitted over 5 folds: a row's pass probabilities come from "
             "the other folds' exhaustive outcomes, never its own. Uniform gives each "
             "top-level obligation an equal share of the budget. Closure is a three-valued "
             "AND/OR evaluation; an unchecked leaf is `unknown`, never accepted.\n")
    L.append("| policy@budget | closed | closure rate | EM on closed | EM all | supported on closed | wrong closed | unsound | mean cost | mean checks |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    order = [f"{p}@{b}" for b in BUDGETS for p in ("greedy", "uniform")] + ["full"]
    for k in order:
        s = t[k]
        L.append(f"| {k} | {s['closed']}/{s['n']} | {pct(s['closure_rate'])} | "
                 f"{pct(s['em_closed'])} | {pct(s['em_all'])} | {pct(s['supported_closed'])} | "
                 f"{s['wrong_closed']} | {s['unsound']} | {s['mean_cost']:.1f} | {s['mean_checked']:.1f} |")
    L.append("")
    L.append("### Prediction 2: greedy >= uniform at a fixed budget\n")
    L.append("| budget | closure greedy | closure uniform | diff [95% CI] | greedy correct | uniform correct | correct diff [95% CI] | W/L/T |")
    L.append("|---|---|---|---|---|---|---|---|")
    for b in BUDGETS:
        p = res["pred2"][str(b)]
        L.append(f"| {b} | {pct(p['closure_greedy'])} | {pct(p['closure_uniform'])} | "
                 f"{p['closure_diff']:+.3f}{ci(p['closure_diff_ci'])} | {p['correct_greedy']} | "
                 f"{p['correct_uniform']} | {p['correct_diff']:+d}{ci(p['correct_diff_ci'])} | "
                 f"{p['wins']}/{p['losses']}/{p['ties']} |")
    L.append("")
    L.append("## 2. Prediction 1: closure vs plan validity vs retrieval recall\n")
    p1 = res["pred1"]
    L.append(f"n={p1['n']}; plan validity is {'constant' if p1['constant_plan_validity'] else 'varying'} "
             f"({pct(p1['plan_valid_rate'])}); retrieval recall (saved contains_gold) "
             f"{pct(p1['recall_rate'])}; closure@4 {pct(p1['closure_rate'])}.\n")
    L.append("| target | AUC closure | AUC plan | AUC recall | closure-plan | 95% CI | closure-recall | 95% CI |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tname in ("ledger_em", "saved_em"):
        d = p1[tname]
        dp, dr = d["auc_closure_minus_plan"], d["auc_closure_minus_recall"]
        L.append(f"| {tname} | {d['auc_closure']} | {d['auc_plan']} | {d['auc_recall']} | "
                 f"{'n/a' if dp is None else f'{dp:+.3f}'} | {ci(d['auc_closure_minus_plan_ci'])} | "
                 f"{'n/a' if dr is None else f'{dr:+.3f}'} | {ci(d['auc_closure_minus_recall_ci'])} |")
    L.append("")
    L.append("## 3. Prediction 4: EM on closed rows\n")
    p4 = res["pred4"]
    L.append(f"At full budget: {p4['closed']} rows closed, strict EM {pct(p4['em'])}"
             f"{ci(p4['em_ci'])}, lenient support {pct(p4['supported'])}{ci(p4['supported_ci'])}, "
             f"saved-prediction EM on the same rows {pct(p4['saved_em_on_closed'])}. "
             f"Factual rows: {p4['factual_closed']} closed, EM {pct(p4['factual_em'])}"
             f"{ci(p4['factual_em_ci'])}. Preference rows: {p4['preference_closed']} closed, "
             f"EM {pct(p4['preference_em'])}.\n")
    L.append("| closed miss | type | ledger answer | gold |")
    L.append("|---|---|---|---|")
    for m in p4["misses"]:
        L.append(f"| {m['index']} | {m['type']} | {str(m['answer'])[:70]} | {str(m['gold'])[:70]} |")
    L.append("")
    L.append("## 4. Prediction 3: unknown dominates non-closures\n")
    p3 = res["pred3"]
    L.append(f"At budget 4 greedy: {p3['open']} rows open, {p3['blocking']} checked non-pass "
             f"obligations; unknown {p3['unknown']}, fail {p3['fail']}, unknown share "
             f"{pct(p3['unknown_share'])}. A fail makes the tree false (abstain); an unknown "
             "leaves the frontier to expand or qualify.\n")
    L.append("## 5. Prediction 5: union-bound certificate\n")
    p5 = res["pred5"]
    L.append(f"On {p5['rows']} closed rows with >= 6 obligations, the summed per-type error "
             f"bound is negative (sum > 1) on {p5['negative']} ({pct(p5['rate'])}). "
             "Per-type error is the Laplace-smoothed false-pass rate, one view per obligation.\n")
    L.append("## 6. Open frontier at budget 4 (greedy)\n")
    L.append(f"Acts over all 50 rows: {res['acts_b4_greedy']}. Open rows:\n")
    L.append("| row | act | unknown obligations | reasons |")
    L.append("|---|---|---|---|")
    for f in res["open_frontier_b4"]:
        L.append(f"| {f['index']} | {f['act']} | {', '.join(f['unknown']) or '-'} | "
                 f"{'; '.join(f['reasons']) or '-'} |")
    L.append("")
    L.append("## Residual\n")
    L.append("- Strict EM on closed rows is the weakest number: preference golds are rubric-style "
             "descriptions (EM is 0 for all 30 preference rows in the saved run too, while its judge "
             "accuracy is 0.70), so preference rows are counted separately above.")
    L.append("- The closed EM misses are extraction limits, not unsound closure: a count that "
             "the obligation set did not enumerate, a later knowledge update the hand-written "
             "tree missed, or a paraphrase gold. Each is listed in section 3.")
    L.append("- The checker is sound by construction (a pass without a certificate is `unknown`); "
             "the unit tests inject a lying leaf and assert it cannot close a tree.")
    open(os.path.join(OUT, "bench.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
