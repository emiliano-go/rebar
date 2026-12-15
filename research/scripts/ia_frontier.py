"""Does the interference-aware write extend the capacity frontier, or only help at low load?
d=256, correlated keys, fact count swept from 1d to 8d total (0.25d..2d per level with 4 levels),
std vs ia, with and without frequent rebinding. Scored against the LATEST binding.
"""
import json
import numpy as np
from ia_delta import run

if __name__ == "__main__":
    d = 256
    rows = []
    print("%-6s %-11s %-5s %-8s %s" % ("facts", "rebind", "rule", "recall", "false"), flush=True)
    for n in (d, 2 * d, 4 * d, 8 * d):
        for rebind in ("none", "frequent"):
            for rule in ("std", "ia"):
                recs = fas = 0.0
                for seed in (0, 1, 2):
                    rng = np.random.default_rng(seed)
                    rec, fa = run(d, n, "correlated", rebind, rule, rng)
                    recs += rec / 3
                    fas += fa / 3
                rows.append(dict(facts=n, per_level=n/4/d, rebind=rebind, rule=rule,
                                 recall=recs, false_ans=fas))
                print("%-6d %-11s %-5s %-8.2f %.2f" % (n, rebind, rule, recs, fas), flush=True)
    json.dump(rows, open("ia_frontier.json", "w"), indent=1)
    print("\n=== frontier (correlated keys, recall vs facts-per-level) ===", flush=True)
    for rebind in ("none", "frequent"):
        for r in [x for x in rows if x["rebind"] == rebind]:
            pass
        std = {x["facts"]: x for x in rows if x["rebind"] == rebind and x["rule"] == "std"}
        ia = {x["facts"]: x for x in rows if x["rebind"] == rebind and x["rule"] == "ia"}
        for n in sorted(std):
            print("  %-10s %0.2fd/level: std %.2f -> ia %.2f  (%+.2f)"
                  % (rebind, n / 4 / d, std[n]["recall"], ia[n]["recall"],
                     ia[n]["recall"] - std[n]["recall"]), flush=True)
    print("IA-FRONTIER-DONE", flush=True)
