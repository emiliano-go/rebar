#!/usr/bin/env python3
"""Does grounding in cited evidence predict correctness? (CPU, stdlib only.)

Uses the 241 LongMemEval rows that carry result.evidence spans, and the subset
that has an independent judge label. Run from anywhere: python3 probe.py
"""
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))
REPORT = os.path.join(ROOT, "lme_llm_judge/qa_bench_main_full_local.json")
CASES = os.path.join(ROOT, "lme_llm_judge/per_case_pass1.csv")


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def flex_in(needle, hay):
    a, b = norm(needle), norm(hay)
    if not a:
        return False
    if a in b:
        return True
    A, B = set(a.split()), set(b.split())
    return len(A) <= 4 and A <= B


def main():
    rows = json.load(open(REPORT))["rows"]
    judge = {c["qid"]: c["indep_label"] == "yes"
             for c in csv.DictReader(open(CASES))}
    out = []
    for r in rows:
        ev = (r.get("result") or {}).get("evidence") or []
        if not ev:
            continue
        text = " ".join(str(e.get("text", "")) for e in ev)
        out.append(dict(
            qid=r["qid"], em=bool(r["em"]),
            gold_in=flex_in(r["gold"], text),
            pred_in=flex_in(r["pred"], text),
            y=judge.get(r["qid"]),
        ))
    print("rows with evidence spans:", len(out))
    for key in ("gold_in", "pred_in"):
        print("%s %.4f" % (key, sum(o[key] for o in out) / len(out)))
    print("EM %.4f" % (sum(o["em"] for o in out) / len(out)))

    print("\n-- EM by gold_in x pred_in --")
    for g in (True, False):
        for p in (True, False):
            d = [o for o in out if o["gold_in"] == g and o["pred_in"] == p]
            if d:
                print("gold_in=%d pred_in=%d n=%3d EM=%.3f"
                      % (g, p, len(d), sum(o["em"] for o in d) / len(d)))

    sub = [o for o in out if o["y"] is not None]
    correct = sum(1 for o in sub if o["y"])
    print("\n-- judge subset n=%d err=%.3f correct=%d --"
          % (len(sub), sum(1 for o in sub if not o["y"]) / len(sub), correct))
    for key in ("gold_in", "pred_in"):
        for v in (True, False):
            d = [o for o in sub if o[key] == v]
            if d:
                print("%s=%d n=%2d err=%.3f" % (
                    key, v, len(d),
                    sum(1 for o in d if not o["y"]) / len(d)))

    print("\n-- gate simulation --")
    rules = {
        "gold_in": lambda o: o["gold_in"],
        "gold_in_and_pred_in": lambda o: o["gold_in"] and o["pred_in"],
        "gold_in_or_pred_in": lambda o: o["gold_in"] or o["pred_in"],
    }
    for name, rule in rules.items():
        kept = [o for o in sub if rule(o)]
        ok = sum(1 for o in kept if o["y"])
        print("%-22s keep=%2d/%2d precision=%.3f recall=%2d/%2d"
              % (name, len(kept), len(sub),
                 ok / len(kept) if kept else 0, ok, correct))


if __name__ == "__main__":
    main()
