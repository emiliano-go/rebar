#!/usr/bin/env python3
"""Offline analysis of the multi-view trace from the 500-row LME run.

The trace (REBAR_MULTIVIEW_TRACE) records, per question, the base answer, the
chosen answer, and every candidate with its view, authority, support, verdict
and check counts.  This script joins it to the saved rows and measures:

  pool recall            gold among all candidate values
  verified pool recall   gold among candidates whose verdict is accept
  selection loss         a correct candidate existed but was not chosen
  view precision         per view, how many of its candidates match gold
  counterfactual EM     what a different selector would have scored

Gold is read only by these measurements; no selector is fitted here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import longmemeval_run as L  # noqa: E402

REPORT = os.path.join(ROOT, "research", "lme_llm_judge",
                      "qa_bench_main_full_local.json")
TRACE = "/data/agent-work/tmp/mv_trace.jsonl"


def match(value: str, golds: list[str]) -> bool:
    v = L.norm(value)
    if not v:
        return False
    vt = v.split()
    for g in golds:
        gt = L.norm(g).split()
        if not gt:
            continue
        if v == " ".join(gt) or gt == vt:
            return True
        # gold tokens as a contiguous run of the candidate
        n = len(gt)
        if any(vt[i:i + n] == gt for i in range(len(vt) - n + 1)):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "mv_analysis.json"))
    args = ap.parse_args()
    rows = json.load(open(REPORT))["rows"]
    by_q = {}
    for r in rows:
        by_q.setdefault(r["question"], r)
    recs = [json.loads(l) for l in open(TRACE, encoding="utf-8")]
    joined = [r for r in recs if r["q"] in by_q]
    # one record per question: keep the one with the most candidates
    best = {}
    for r in joined:
        k = r["q"]
        if k not in best or len(r.get("candidates") or ()) > len(best[k].get("candidates") or ()):
            best[k] = r
    joined = list(best.values())
    stat = Counter()
    view = defaultdict(Counter)
    cf = defaultdict(Counter)
    for r in joined:
        row = by_q[r["q"]]
        if row.get("abst") or str(row.get("gold", "")).lower().startswith(
                "the information provided is not enough"):
            continue
        golds = L.gold_refs(row["gold"])
        stat["n"] += 1
        cands = r.get("candidates") or []
        ver = [c for c in cands if c.get("ok")]
        pool = any(match(c.get("value"), golds) for c in cands)
        vpool = any(match(c.get("value"), golds) for c in ver)
        base_ok = bool(L.em_f1(r.get("base") or "", golds)[0])
        chosen = r.get("chosen") or r.get("base")
        chosen_ok = bool(L.em_f1(chosen or "", golds)[0])
        stat["pool"] += pool
        stat["verified_pool"] += vpool
        stat["base_ok"] += base_ok
        stat["chosen_ok"] += chosen_ok
        if pool and not chosen_ok:
            stat["selection_loss"] += 1
        if vpool and not chosen_ok:
            stat["verified_selection_loss"] += 1
        if not cands:
            stat["no_candidates"] += 1
        for c in cands:
            hit = match(c.get("value"), golds)
            view[c.get("view")]["n"] += 1
            view[c.get("view")]["gold"] += hit
            view[c.get("view")]["verified"] += bool(c.get("ok"))
            view[c.get("view")]["verified_gold"] += bool(c.get("ok")) and hit
        # counterfactual selectors
        def score_sel(name, pick):
            c = pick(cands) if cands else None
            v = c.get("value") if c else r.get("base")
            cf[name]["em"] += bool(L.em_f1(v or "", golds)[0])
            cf[name]["n"] += 1
        score_sel("max_authority", lambda cs: max(cs, key=lambda c: (
            c.get("authority", 0), c.get("support", 0), c.get("confidence", 0))))
        score_sel("max_verified", lambda cs: (
            max([c for c in cs if c.get("ok")], key=lambda c: (
                c.get("authority", 0), c.get("support", 0)))
            if any(c.get("ok") for c in cs) else None))
        score_sel("max_support", lambda cs: max(cs, key=lambda c: c.get("support", 0)))
        score_sel("reader_only", lambda cs: next(
            (c for c in cs if c.get("view") == "reader"), None))
    n = max(1, stat["n"])
    print(f"joined questions: {stat['n']}")
    for k in ("pool", "verified_pool", "base_ok", "chosen_ok", "selection_loss",
              "verified_selection_loss", "no_candidates"):
        print(f"  {k:24s} {stat[k]:3d} = {stat[k]/n:.3f}")
    print("\nper-view candidate precision:")
    for v, c in sorted(view.items(), key=lambda kv: -kv[1]["n"]):
        if c["n"]:
            print(f"  {v:12s} n={c['n']:4d} gold={c['gold']:4d} "
                  f"({c['gold']/c['n']:.2f}) verified={c['verified']:4d} "
                  f"verified_gold={c['verified_gold']:4d}")
    print("\ncounterfactual EM:")
    for k, v in cf.items():
        print(f"  {k:14s}: {v['em']}/{v['n']} = {v['em']/max(1,v['n']):.3f}")
    out = {"joined": stat["n"], "counts": dict(stat),
           "views": {k: dict(v) for k, v in view.items()},
           "counterfactual_em": {k: v["em"] / max(1, v["n"])
                                 for k, v in cf.items()}}
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
