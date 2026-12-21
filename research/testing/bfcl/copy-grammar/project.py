#!/usr/bin/env python3
"""Combine the measured coverage, the arm and the pointer pilot into the
projected argument EM of the C2 alphabet.

Projected arg EM(p_span, p_template) =
    (p_span * (span + canon + join) + p_template * template + 0 * free) / args

The pointer pilot supplies p_span; p_template is swept because a template is
a choice inside a closed schema-derived trie (444 entries over these schemas)
and was not measured with the model.  Break-even is the p_span at which the
projection equals the arm's measured argument EM.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def main():
    cov = json.load(open(os.path.join(RES, "span-study.json")))["total"]
    probe = json.load(open(os.path.join(RES, "pointer-probe.json")))
    arm = json.load(open(os.path.join(RES, "arm-probe.json")))["total"]

    best = max(probe["rank_sweep"], key=lambda r: r["em"])
    p_span = best["em"]
    n = cov["args"]
    spanish = cov["best:span"] + cov["best:canon"] + cov["best:join"]
    template = cov["best:template"]
    free = cov["best:free"]

    rows = []
    for pt in (0.9, 1.0):
        for ps in (p_span, 0.5, 0.6, 0.8, 1.0):
            em = (ps * spanish + pt * template) / n
            rows.append({"p_span": ps, "p_template": pt,
                         "projected_arg_em": em})
    baseline = arm["correct"] / arm["args"]
    # break-even p_span with p_template = 1
    breakeven = (baseline * n - template) / spanish
    out = {"coverage": {"args": n, "spanish": spanish,
                        "template": template, "free": free,
                        "covered": spanish + template},
           "pointer": {"best_rank": best["rank"], "top1": best["top1"],
                       "top5": best["top5"], "span_em": best["em"],
                       "n_test": best["n_test"], "n_train": best["n_train"],
                       "params": best["params"]},
           "arm": {"args": arm["args"], "correct": arm["correct"],
                   "arg_em": baseline},
           "projection": rows,
           "breakeven_p_span_at_template_1": breakeven,
           "oracle_arg_em": (spanish + template) / n}
    with open(os.path.join(RES, "projection.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("coverage: args=%d span-ish=%d template=%d free=%d"
          % (n, spanish, template, free))
    print("pointer pilot: rank=%d params=%d top1=%.3f span-EM=%.3f "
          "(train %d / test %d)" % (best["rank"], best["params"],
                                   best["top1"], best["em"],
                                   best["n_train"], best["n_test"]))
    print("arm argument EM = %.3f (%d/%d)" % (baseline, arm["correct"],
                                              arm["args"]))
    for r in rows:
        print("  p_span=%.3f p_template=%.2f -> projected arg EM %.3f"
              % (r["p_span"], r["p_template"], r["projected_arg_em"]))
    print("break-even p_span (p_template=1): %.3f" % breakeven)
    print("oracle (perfect selection): %.3f" % ((spanish + template) / n))


if __name__ == "__main__":
    main()
