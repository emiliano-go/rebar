"""Interference-aware delta rule (2611.34985) vs the standard rule, on our worst regime.

Our capacity sweep measured: correlated keys + frequent rebinding -> recall collapses. IA-DeltaNet
gives the mechanism: the delta-rule correction is written along the QUERY key, so it leaks into
every past key that is not orthogonal to it; with correlated keys, that is every key. Their fix:
write along a PRECONDITIONED direction u = C^-1 k (normalized so u.k = 1, which keeps the
current-key correction exact), where C is the uncentered covariance of past keys, diagonal
approximation here, exactly as in the paper. This A/Bs the two rules on:
  recall of the LATEST binding (rebound keys must return their newest value)
  recall of untouched keys (interference on bystanders)
  false-answer rate on never-stored keys
"""
import json
import numpy as np
from slowpath_capacity import make_keys, unit, FALSE_THRESH

def write_std(M, k, v, state):
    kh = k / (np.linalg.norm(k) + 1e-9)
    M += np.outer(v - M @ kh, kh)
    state["C"] += kh * kh

def write_ia(M, k, v, state):
    # preconditioned write direction: downweight directions already used by past keys
    kh = k / (np.linalg.norm(k) + 1e-9)
    u = kh / (state["C"] + 1e-6)
    u = u / (u @ kh)          # u.k = 1 keeps the current-key correction exact
    M += np.outer(v - M @ kh, u)
    state["C"] += kh * kh

def run(d, n_facts, key_mode, rebind, rule, rng, levels=4):
    keys = make_keys(n_facts, d, key_mode, rng)
    mems = [np.zeros((d, d)) for _ in range(levels)]
    states = [{"C": np.full(d, 1e-3)} for _ in range(levels)]
    w = write_std if rule == "std" else write_ia
    latest = [None] * n_facts          # the value currently bound to each key
    for i in range(n_facts):
        lvl = i % levels
        v = unit(rng.standard_normal(d))
        w(mems[lvl], keys[i], v, states[lvl])
        latest[i] = v
        if rebind == "frequent" and i % 2 == 0:
            v2 = unit(rng.standard_normal(d))
            w(mems[lvl], keys[i], v2, states[lvl])
            latest[i] = v2
        elif rebind == "occasional" and i % 7 == 0:
            v2 = unit(rng.standard_normal(d))
            w(mems[lvl], keys[i], v2, states[lvl])
            latest[i] = v2
    gates = np.array([1.0, 0.5, 0.25, 0.125])[:levels]
    L = np.stack([l_ for l_ in latest])          # [n, d] expected values, one per key
    hit = 0
    for i in range(n_facts):
        q = keys[i]
        r = sum(g * (M @ q) for g, M in zip(gates, mems))
        r = r / (np.linalg.norm(r) + 1e-12)
        hit += int(np.argmax(L @ r) == i)
    probe = make_keys(256, d, "random", rng)
    fa = 0
    for q in probe:
        r = sum(g * (M @ q) for g, M in zip(gates, mems))
        r = r / (np.linalg.norm(r) + 1e-12)
        fa += int(float(np.max(L @ r)) > FALSE_THRESH)
    return hit / n_facts, fa / 256

if __name__ == "__main__":
    print("%-12s %-11s %-8s %-5s %-9s %s" % ("keys", "rebind", "rule", "seed", "recall", "false-ans"), flush=True)
    rows = []
    for key_mode in ("random", "correlated"):
        for rebind in ("none", "occasional", "frequent"):
            for rule in ("std", "ia"):
                recs = fas = 0.0
                for seed in (0, 1, 2):
                    rng = np.random.default_rng(seed)
                    rec, fa = run(256, 512, key_mode, rebind, rule, rng)
                    recs += rec / 3
                    fas += fa / 3
                    rows.append(dict(keys=key_mode, rebind=rebind, rule=rule, seed=seed, recall=rec, false_ans=fa))
                    print("%-12s %-11s %-8s %-5d %-9.2f %.2f" % (key_mode, rebind, rule, seed, rec, fa), flush=True)
                print("%-12s %-11s %-8s %-5s %-9.2f %.2f   <-- mean" % (key_mode, rebind, rule, "", recs, fas), flush=True)
    json.dump(rows, open("ia_delta.json", "w"), indent=1)
    print("\n=== verdict at d=256, 2d facts, 4 levels (mean of 3 seeds) ===", flush=True)
    agg = {}
    for r in rows:
        agg.setdefault((r["keys"], r["rebind"], r["rule"]), []).append((r["recall"], r["false_ans"]))
    for (km, rb, rule), v in sorted(agg.items()):
        rec = sum(x[0] for x in v) / len(v)
        fa = sum(x[1] for x in v) / len(v)
        agg[(km, rb, rule)] = (rec, fa)
    for km in ("random", "correlated"):
        for rb in ("none", "occasional", "frequent"):
            s = agg[(km, rb, "std")]
            i = agg[(km, rb, "ia")]
            print("  %-11s %-11s std %.2f/%.2f -> ia %.2f/%.2f   recall %+.2f, false %+.2f"
                  % (km, rb, s[0], s[1], i[0], i[1], i[0] - s[0], i[1] - s[1]), flush=True)
    print("IA-DELTA-DONE", flush=True)
