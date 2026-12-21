#!/usr/bin/env python3
"""S6 stack on OCMC's own 50 hand-written obligation trees.

The generic OCMC gate in run_s6.py auto-builds obligations from the question;
this driver instead uses OCMC's native specs, so the OCMC stage is the one its
individual test measured.  ASC, IIMT, CEA and JAME run unchanged around it.

    TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/s6/run_s6_native.py
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import stack

HERE = Path(__file__).resolve().parent
OCMC = stack.SM / "ocmc"
BUDGET = 8
PRIORS = {t: 0.5 for t in ("entity", "attribute", "time", "aggregate",
                          "preference", "absence", "authority",
                          "admissibility", "judge")}


def load_ocmc_run():
    spec = importlib.util.spec_from_file_location("ocmc_run", OCMC / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def saved_docs(row):
    docs = []
    d = None
    for ing in row.get("ingests") or []:
        if ing.get("source"):
            d = ing["source"]
            break
    if not d:
        return []
    for name in sorted(stack.os.listdir(d)):
        p = stack.os.path.join(d, name)
        if stack.os.path.isfile(p):
            docs.append((name, open(p, encoding="utf-8", errors="replace").read()))
    return docs


def sid_of(text):
    import re
    m = re.match(r"#\s*Session\s+(\S+)", text or "")
    return m.group(1) if m else None


def docs_for(docs, ctx):
    """Baseline docs re-keyed to the condition's own session set and order."""
    by_sid = {}
    for name, text in docs:
        sid = sid_of(text)
        if sid:
            by_sid[sid] = (name, text)
    out = []
    for sid, _date, _text in ctx.sessions:
        if sid in by_sid:
            out.append(by_sid[sid])
    return out


def judge_tier(answer, gold, indep):
    row = {"pred": answer or "", "gold": gold,
           "indep_label": (indep or {}).get("indep_label")}
    return stack.jame.answer_tier(row)[0]


def evaluate_spec(spec, ctx, docs):
    corpus = stack.ocmc.Corpus(docs)
    leaves = run_mod.make_leaves(spec)
    picks = stack.ocmc.allocate(spec["tree"], leaves, BUDGET, PRIORS)
    for lid in picks:
        leaves[lid].resolve(corpus, ctx.question)
    closure = stack.ocmc.close(spec["tree"], leaves)
    answer = (stack.ocmc.answer_from(spec, leaves, corpus)
              if closure.closed else None)
    cert_pass = all(leaves[lid].status == "pass"
                    for lid in closure.cert_leaves)
    ret = stack.iimt_retrieval(ctx)
    gates = {
        "asc": stack.gate_asc(ctx).passed,
        "iimt": stack.gate_iimt(ctx, ret).passed,
        "cea": stack.gate_cea(ctx, ret["got"]).passed,
    }
    all_gates = all(gates.values())
    em = stack.ocmc.em(answer or "", ctx.gold) if answer is not None else 0
    saved_em = int(ctx.saved.get("em") or 0)
    return {
        "index": spec["index"], "qid": ctx.qid, "type": ctx.type,
        "condition": ctx.condition,
        "closed": closure.closed, "value": closure.value, "act": closure.act,
        "cert_pass": cert_pass, "sound": stack.ocmc.sound(
            spec["tree"], leaves, corpus, ctx.question),
        "answer": answer, "gold": ctx.gold, "em": em, "saved_em": saved_em,
        "saved_pred": ctx.pred,
        "saved_tier": judge_tier(ctx.pred, ctx.gold, ctx.indep),
        "tier": judge_tier(answer, ctx.gold, ctx.indep),
        "gates": gates, "n_picked": len(picks),
        "arms": {
            "baseline": True,
            "ocmc": answer is not None,
            "ocmc_proof": bool(answer is not None and cert_pass),
            "stack": bool(answer is not None and all_gates),
            "stack_proof": bool(answer is not None and cert_pass and all_gates),
        },
    }


def summarize(records, arm):
    n = len(records)
    acc = [r for r in records if r["arms"][arm]]
    if arm == "baseline":
        ems = [r["saved_em"] for r in records]
        em_acc = [r["saved_em"] for r in acc]
        tiers = [r["saved_tier"] for r in acc]
    else:
        ems = [r["em"] if r["arms"][arm] else 0 for r in records]
        em_acc = [r["em"] for r in acc]
        tiers = [r["tier"] for r in acc]
    return {"n": n, "accepted": len(acc),
            "coverage": round(len(acc) / n, 4) if n else None,
            "em_all": round(sum(ems) / n, 4) if n else None,
            "em_accepted": round(sum(em_acc) / len(acc), 4) if acc else None,
            "tier_T0T2": round(sum(1 for t in tiers if t in ("T0", "T1", "T2"))
                              / len(acc), 4) if acc else None}


def main():
    global run_mod
    run_mod = load_ocmc_run()
    specs = run_mod.load_specs()
    cases, saved, indep = stack.load_inputs()
    by_qid = {c["question_id"]: c for c in cases}
    by_index = {r["index"]: r for r in saved.values()}
    out = {"schema": "s6-native-ocmc/v1", "n_specs": len(specs),
           "budget": BUDGET, "priors": PRIORS, "conditions": {}}
    for condition in ("baseline", "masked", "shuffled"):
        records = []
        t0 = time.time()
        for spec in specs:
            row = by_index[spec["index"]]
            case = by_qid[row["qid"]]
            if condition != "baseline":
                case = stack.lme.make_variant(case, condition, seed=spec["index"])
            ctx = stack.build_ctx(case, saved, indep)
            docs = (saved_docs(row) if condition == "baseline"
                    else docs_for(saved_docs(row), ctx))
            records.append(evaluate_spec(spec, ctx, docs))
        out["conditions"][condition] = {
            "seconds": round(time.time() - t0, 1),
            "arms": {a: summarize(records, a) for a in
                     ("baseline", "ocmc", "ocmc_proof", "stack", "stack_proof")},
            "closed": sum(1 for r in records if r["closed"]),
            "closed_unsound": sum(1 for r in records
                                  if r["closed"] and not r["sound"]),
            "rows": records,
        }
        print(condition, out["conditions"][condition]["arms"], flush=True)
    path = HERE / "results_native.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    print("wrote", path)


if __name__ == "__main__":
    main()
