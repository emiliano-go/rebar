#!/usr/bin/env python3
"""Judge commit policy in the QA evaluation path.

Commit on the local judge's yes (or f1 >= tau), escalate the rest to the
independent judge.  Reports committed precision/coverage, escalation cost and
realised accuracy on the paired rows, and the projected escalation cost on the
full-500 runs where only the local judge exists.
"""
import json
import math
import os

PAIRED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..",
                      "research", "lme_llm_judge", "results_pass1.json")
FULL = ["/data/agent-work/lme-semantic-results/sem-final.json",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..",
                     "research", "lme_llm_judge", "qa_bench_main_full_local.json")]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_results.json")
Z = 1.959963984540054


def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    c = p + Z * Z / (2 * n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def policy(rows, tau):
    """tau=None means commit on local yes only."""
    commit = [bool(r["local_label"] == "yes") or (tau is not None and r["f1"] >= tau)
              for r in rows]
    y = [r["indep_label"] == "yes" for r in rows]
    n = len(rows)
    cc = sum(commit)
    cp = sum(1 for c, t in zip(commit, y) if c and t)
    escalated = n - cc
    recovered = sum(1 for c, t in zip(commit, y) if not c and t)
    return {
        "tau": tau,
        "n": n,
        "committed": cc, "coverage": cc / n,
        "committed_precision": cp / cc if cc else None,
        "committed_precision_wilson": wilson(cp, cc) if cc else None,
        "escalated": escalated, "escalation_cost": escalated / n,
        "realised_accuracy": (cp + recovered) / n,
        "realised_accuracy_wilson": wilson(cp + recovered, n),
    }


def main():
    rows = [r for r in json.load(open(PAIRED))["rows"] if not r["abst"]]
    res = {"paired": {str(tau): policy(rows, tau)
                      for tau in (None, 0.2, 0.5, 0.7)}}
    res["projected"] = {}
    for path in FULL:
        full = [r for r in json.load(open(path))["rows"] if not r.get("abst")]
        n = len(full)
        entry = {"n": n, "local_yes": sum(1 for r in full if r.get("judge_label"))}
        for tau in (None, 0.2, 0.5, 0.7):
            if tau is None:
                esc = sum(1 for r in full if not r.get("judge_label"))
            else:
                esc = sum(1 for r in full
                          if not r.get("judge_label") and r.get("f1", 0) < tau)
            entry[str(tau)] = {"escalated": esc, "cost": esc / n}
        res["projected"][os.path.basename(path)] = entry
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    for k, v in res["paired"].items():
        print("paired tau %s: coverage %.3f precision %.4f escalate %.3f realised %.4f"
              % (k, v["coverage"], v["committed_precision"], v["escalation_cost"],
                 v["realised_accuracy"]))
    for k, v in res["projected"].items():
        print("projected %s (n=%d, local yes %d):" % (k, v["n"], v["local_yes"]),
              {t: round(v[t]["cost"], 3) for t in ("None", "0.2", "0.5", "0.7")})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
