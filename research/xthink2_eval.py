"""Per-depth accuracy of a hops checkpoint at a chosen number of draws.

The trainer's own final read uses eval_n * 2 (32 examples per depth). On the
constant-depth arm that reads depth 2 at 0.125 with a standard error near 0.06,
so an arm that moved it to 0.3 would be inside the noise. This reads the same
checkpoint at n * seeds draws per depth and prints hits, so a difference worth
acting on has to clear a stated bar.

Aggregation is exact: evaluate() returns hits / n_per, and n_per is known, so
hits = round(acc * n_per) recovers the count that was actually measured.
"""
import argparse
import json
import sys

REBAR = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, REBAR)

from xthink2 import evaluate, load_ckpt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=128, help="draws per depth per seed")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    a = ap.parse_args()

    model, ck = load_ckpt(a.ckpt, a.seq)
    kmax, levels = int(ck["kmax"]), ck["levels"]

    # every level, not just levels[0]: a recur checkpoint carries passes 1, 2
    # and 4, and the pass that matters is the last one
    tot = {lev: {d: [0, 0] for d in range(1, kmax + 1)} for lev in levels}
    for s in range(a.seeds):
        acc = evaluate(model, ck["arm"], ck["task"], kmax, a.seq, a.n,
                       ck["given"], levels, seed=999 + s)
        for lev in levels:
            for d in range(1, kmax + 1):
                tot[lev][d][0] += int(round(acc[lev][d] * a.n))
                tot[lev][d][1] += a.n

    for lev in levels:
        if len(levels) > 1:
            print(f"passes {lev}")
        stored = ck.get("acc", {}).get(lev, {})
        for d in range(1, kmax + 1):
            h, n = tot[lev][d]
            s0 = stored.get(d)
            note = (f"  (trainer read {s0:.4f} at {ck.get('eval_n', 32)} draws)"
                    if s0 is not None else "")
            print(f"depth {d}  {h}/{n}  {h / n:.4f}{note}")
    print(json.dumps({"ckpt": a.ckpt,
                      "passes": {str(lev): {str(d): tot[lev][d][0] / tot[lev][d][1]
                                            for d in range(1, kmax + 1)}
                                 for lev in levels}}))


if __name__ == "__main__":
    main()
