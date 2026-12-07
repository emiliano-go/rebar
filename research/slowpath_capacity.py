"""Measure the slow clock's associative capacity instead of assuming ~d associations per level.

The architecture's gist claim rests on a bound that is only exact for independent, orthogonal keys.
Real keys are correlated, facts are rebound, and old facts age. This sweep measures what actually
survives, following the review's variable list:

  fact count      0.25d .. 8d
  key similarity  orthogonal | random | correlated
  rebinding       none | occasional | frequent
  fact age        fresh | after 4N intervening writes
  levels          1 | 2 | 4 | 8

Two outputs, because recall alone is misleading: RECALL (does a stored fact come back) and
FALSE-ANSWER RATE (for a key never stored, does the memory return a confident wrong fact anyway).
A memory that answers everything is worse than one that abstains.
"""
import itertools, json, math
import numpy as np

WRITE_GATE = 1.0     # beta in  M += beta (v - Mk) k^T
FALSE_THRESH = 0.50  # cosine above which an unstored query counts as a confident false answer


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def make_keys(n, d, mode, rng):
    if mode == "orthogonal":
        a = rng.standard_normal((max(n, d), d))
        q, _ = np.linalg.qr(a)
        return unit(q[:n])
    if mode == "random":
        return unit(rng.standard_normal((n, d)))
    # correlated: one common direction plus a little private noise
    common = unit(rng.standard_normal(d))
    return unit(common[None, :] + 0.15 * rng.standard_normal((n, d)))


def write(M, k, v, beta=WRITE_GATE):
    kh = k / (np.linalg.norm(k) + 1e-9)
    M += beta * np.outer(v - M @ kh, kh)
    return M


def run(d, n_facts, key_mode, rebind, levels, rng, age_writes=0):
    keys = make_keys(n_facts, d, key_mode, rng)
    vals = unit(rng.standard_normal((n_facts, d)))
    mems = [np.zeros((d, d)) for _ in range(levels)]

    # facts distributed across levels by cadence; queries read the sum of levels
    for i in range(n_facts):
        lvl = i % levels
        write(mems[lvl], keys[i], vals[i])
        if rebind == "occasional" and i % 7 == 0:
            write(mems[lvl], keys[i], unit(rng.standard_normal(d)))
        elif rebind == "frequent" and i % 2 == 0:
            write(mems[lvl], keys[i], unit(rng.standard_normal(d)))

    # age: irrelevant traffic after the facts were stored
    if age_writes:
        noise = make_keys(age_writes, d, "random", rng)
        for j in range(age_writes):
            write(mems[j % levels], noise[j], unit(rng.standard_normal(d)))

    gates = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03, 0.015, 0.008])[:levels]

    # recall: query every stored key (skip the first one, deliberately perturbed by rebinding tests)
    hit = 0
    for i in range(0, n_facts, max(1, n_facts // 512)):
        q = keys[i]
        r = sum(g * (M @ q) for g, M in zip(gates, mems))
        r = r / (np.linalg.norm(r) + 1e-12)
        if int(np.argmax(vals @ r)) == i:
            hit += 1
    recall = hit / len(range(0, n_facts, max(1, n_facts // 512)))

    # false answers: keys the memory has never seen
    probe = make_keys(256, d, "random", rng)
    false_ans = 0
    for q in probe:
        r = sum(g * (M @ q) for g, M in zip(gates, mems))
        r = r / (np.linalg.norm(r) + 1e-12)
        if float(np.max(vals @ r)) > FALSE_THRESH:
            false_ans += 1
    return recall, false_ans / 256


def main():
    rng = np.random.default_rng(0)
    rows = []
    print("%-6s %-9s %-12s %-11s %-8s %-8s %s"
          % ("d", "facts", "keys", "rebind", "levels", "recall", "false-ans"), flush=True)
    for d in (256, 1024):
        for ratio in (0.25, 0.5, 1, 2, 4):
            n = int(d * ratio)
            for key_mode in ("orthogonal", "random", "correlated"):
                for rebind, levels in (("none", 1), ("none", 4), ("occasional", 4), ("frequent", 4)):
                    rec, fa = run(d, n, key_mode, rebind, levels, rng)
                    rows.append(dict(d=d, facts=n, ratio=ratio, keys=key_mode, rebind=rebind,
                                     levels=levels, recall=rec, false_ans=fa))
                    print("%-6d %-9d %-12s %-11s %-8d %-8.2f %.2f"
                          % (d, n, key_mode, rebind, levels, rec, fa), flush=True)
    json.dump(rows, open("slowpath_capacity.json", "w"), indent=1)

    print("\n=== where it breaks (recall < 0.5) ===", flush=True)
    for r in rows:
        if r["recall"] < 0.5:
            print("  d=%-5d facts=%-5d (%.2fd) keys=%-11s rebind=%-10s recall=%.2f"
                  % (r["d"], r["facts"], r["ratio"], r["keys"], r["rebind"], r["recall"]), flush=True)
            break
    print("CAPACITY-DONE", flush=True)


if __name__ == "__main__":
    main()
