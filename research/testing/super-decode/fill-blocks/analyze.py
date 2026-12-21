#!/usr/bin/env python3
"""Analyze the fill-blocks sweeps for super-decode finding 08.

Reads sweep-{baseline,block8,gemm}.jsonl and logits/{base,block8,gemm}.<n>.f32
from this directory. Fits T(n) = a + b*n + c*ceil(n/B) for B in {8,16,inf},
tests the residual for a period-8 sawtooth, and checks logit parity.
Writes summary.json and prints a report.
"""
import json
import math
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ["baseline", "block8", "gemm"]


def load(mode):
    rows = [json.loads(line) for line in open(HERE / f"sweep-{mode}.jsonl")]
    return {r["n"]: r for r in rows}


def solve(a, b):
    """Gaussian elimination for a small dense system."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            return None
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def ols(xs, ys):
    """Least squares with an intercept; xs is a list of feature rows."""
    k = len(xs[0]) + 1
    a = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for x, y in zip(xs, ys):
        row = [1.0] + x
        for i in range(k):
            b[i] += row[i] * y
            for j in range(k):
                a[i][j] += row[i] * row[j]
    coef = solve(a, b)
    if coef is None:
        return None
    pred = [coef[0] + sum(c * v for c, v in zip(coef[1:], x)) for x in xs]
    resid = [y - p for y, p in zip(ys, pred)]
    rss = sum(r * r for r in resid)
    mean = sum(ys) / len(ys)
    tss = sum((y - mean) ** 2 for y in ys)
    rmse = math.sqrt(rss / len(ys))
    r2 = 1 - rss / tss if tss > 0 else 0.0
    aic = len(ys) * math.log(rss / len(ys) + 1e-30) + 2 * k
    # Standard errors from the normal equations: se_j = sqrt(s2 * inv(X'X)_jj).
    n = len(ys)
    s2 = rss / max(1, n - k)
    se = []
    for j in range(k):
        e = [1.0 if i == j else 0.0 for i in range(k)]
        col = solve([row[:] for row in a], e)
        se.append(math.sqrt(max(0.0, s2 * col[j])) if col else 0.0)
    return {"coef": coef, "se": se, "rmse": rmse, "r2": r2, "aic": aic, "resid": resid}


def f32(path):
    raw = path.read_bytes()
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def eta2(res, ns, p):
    groups = {}
    for n, r in zip(ns, res):
        groups.setdefault(n % p, []).append(r)
    mean = sum(res) / len(res)
    means = {k: sum(v) / len(v) for k, v in groups.items()}
    between = sum(len(v) * (means[k] - mean) ** 2 for k, v in groups.items())
    total = sum((r - mean) ** 2 for r in res)
    return between / total if total > 0 else 0.0


def perm_p(res, ns, p, iters=4000, seed=8):
    """How often a random relabelling explains at least as much by period p."""
    obs = eta2(res, ns, p)
    rnd = random.Random(seed)
    work = res[:]
    hits = 0
    for _ in range(iters):
        rnd.shuffle(work)
        if eta2(work, ns, p) >= obs:
            hits += 1
    return (hits + 1) / (iters + 1)


def ulp(a, b):
    def key(v):
        i = struct.unpack("<i", struct.pack("<f", v))[0]
        return i if i >= 0 else -0x80000000 - i
    return abs(key(a) - key(b))


def fill_gain(d, ns, unit):
    """Throughput headroom of serving the whole block: tok/s at the block end
    over tok/s at n, for every partial n whose block end is in range."""
    gains = []
    for n in ns:
        end = unit * math.ceil(n / unit)
        if end == n or end > ns[-1]:
            continue
        gains.append(d[end]["tok_s_cpu"] / d[n]["tok_s_cpu"] - 1)
    gains.sort()
    return {
        "unit": unit,
        "median": gains[len(gains) // 2],
        "min": gains[0],
        "max": gains[-1],
    }


def parity(mode):
    out = {}
    paths = sorted(
        (HERE / "logits").glob("base.*.f32"), key=lambda p: int(p.stem.split(".")[1])
    )
    for p in paths:
        n = int(p.stem.split(".")[1])
        a = f32(p)
        b = f32(HERE / "logits" / f"{mode}.{n}.f32")
        diff = [abs(p - q) for p, q in zip(a, b)]
        rel = [abs(p - q) / abs(p) for p, q in zip(a, b) if abs(p) > 1e-3]
        out[n] = {
            "max_abs": max(diff),
            "max_rel": max(rel) if rel else 0.0,
            "max_ulp": max(ulp(p, q) for p, q in zip(a, b)),
            "median_ulp": sorted(ulp(p, q) for p, q in zip(a, b))[len(a) // 2],
            "differing": sum(1 for p, q in zip(a, b) if struct.pack("<f", p) != struct.pack("<f", q)),
            "total": len(a),
        }
    return out


def kernel():
    rows = [json.loads(line) for line in open(HERE / "kernel-sweep.jsonl")]
    d = {r["n"]: r for r in rows}
    ns = sorted(d)
    ks = [d[n]["block8_ms"] for n in ns]
    fit = ols([[math.ceil(n / 8)] for n in ns], ks)
    fit_lin = ols([[n] for n in ns], ks)
    # Flat within a block? Ratio of each block's spread to its mean.
    spread = {}
    for k in range(1, 6):
        vals = [d[n]["block8_ms"] for n in ns if (n - 1) // 8 == k - 1]
        spread[k] = {
            "min": min(vals),
            "max": max(vals),
            "mean": sum(vals) / len(vals),
            "max_over_min": max(vals) / min(vals),
        }
    # Where does tok/s bottom out inside each block?
    minima = {}
    for k in range(1, 6):
        vals = [(n, d[n]["block8_tok_s"]) for n in ns if (n - 1) // 8 == k - 1]
        minima[k] = min(vals, key=lambda v: v[1])
    # Admission gain: serving the full block costs one more row's stores than
    # serving the partial one, so compare tok/s at n with tok/s at 8*ceil(n/8).
    gain = {
        n: d[8 * math.ceil(n / 8)]["block8_tok_s"] / d[n]["block8_tok_s"] - 1
        for n in ns
        if n % 8 != 0
    }
    return {
        "fit_block8": {k: fit[k] for k in ("coef", "rmse", "r2")},
        "fit_lin": {k: fit_lin[k] for k in ("coef", "rmse", "r2")},
        "per_block": spread,
        "tok_s_minimum": minima,
        "admission_gain": gain,
        "max_abs_diff_tail": max(d[n]["max_abs_diff_tail"] for n in ns),
        "speedup_min": min(d[n]["speedup"] for n in ns),
        "speedup_max": max(d[n]["speedup"] for n in ns),
    }


def main():
    data = {m: load(m) for m in MODES}
    ns = sorted(data["block8"])
    summary = {"n_range": [ns[0], ns[-1]], "modes": {}}

    for mode in MODES:
        d = data[mode]
        ys = [d[n]["cpu_ms_median"] for n in ns]
        fits = {}
        for name, block in [("lin", None), ("block8", 8), ("block16", 16)]:
            xs = [[n] if block is None else [n, math.ceil(n / block)] for n in ns]
            fits[name] = ols(xs, ys)
        # Residual periodicity after the plain linear model: which period p
        # explains the most of the residual variance?
        res = fits["lin"]["resid"]
        periods = {p: eta2(res, ns, p) for p in range(2, 17)}
        best_p = max(periods, key=periods.get)
        period_p = {p: perm_p(res, ns, p) for p in (8, 16)}

        dtdn = {}
        for i, n in enumerate(ns):
            if 0 < i < len(ns) - 1:
                dtdn[n] = (d[n + 1]["cpu_ms_median"] - d[n - 1]["cpu_ms_median"]) / 2
        boundary = [v for n, v in dtdn.items() if n % 8 == 1]
        other = [v for n, v in dtdn.items() if n % 8 != 1]
        summary["modes"][mode] = {
            "fits": {
                k: {kk: v[kk] for kk in ("coef", "se", "rmse", "r2", "aic")}
                for k, v in fits.items()
            },
            "period_eta2": periods,
            "period_perm_p": period_p,
            "best_period": best_p,
            "dtdn_boundary_mean": sum(boundary) / len(boundary),
            "dtdn_other_mean": sum(other) / len(other),
            "toks": {n: d[n]["tok_s_cpu"] for n in ns},
            "fill_gain": fill_gain(d, ns, 8 if mode == "block8" else 16),
        }

    summary["parity_block8_vs_base"] = parity("block8")
    summary["parity_gemm_vs_base"] = parity("gemm")
    summary["kernel"] = kernel()
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    print("mode      T(n) fit                          rmse   R2     AIC")
    for mode in MODES:
        for name, f in summary["modes"][mode]["fits"].items():
            print(
                f"{mode:9s} {name:7s} a={f['coef'][0]:8.2f} b={f['coef'][1]:7.4f}"
                + (
                    f" c={f['coef'][2]:6.3f}+-{f['se'][2]:.3f}"
                    if len(f['coef']) > 2
                    else " " * 18
                )
                + f" {f['rmse']:6.3f} {f['r2']:6.3f} {f['aic']:8.1f}"
            )
        m = summary["modes"][mode]
        print(f"          best period {m['best_period']}  eta2(8)={m['period_eta2'][8]:.3f}"
              f" (p={m['period_perm_p'][8]:.4f}) eta2(16)={m['period_eta2'][16]:.3f}"
              f" (p={m['period_perm_p'][16]:.4f})  dT/dn at n%8==1"
              f" {m['dtdn_boundary_mean']:.3f} vs elsewhere {m['dtdn_other_mean']:.3f} ms/token")
        g = m["fill_gain"]
        print(f"          fill gain: median {g['median'] * 100:.1f}%  min {g['min'] * 100:.1f}%"
              f"  max {g['max'] * 100:.1f}%  (unit {g['unit']} rows)")
    k = summary["kernel"]
    print("\nkernel (blocks.0.w1, real weights)")
    print(f"  block8 T(n) = {k['fit_block8']['coef'][0]:.4f} + {k['fit_block8']['coef'][1]:.4f}*ceil(n/8)"
          f"  rmse {k['fit_block8']['rmse']:.4f}"
          f" ms  R2 {k['fit_block8']['r2']:.4f}   (plain linear: rmse {k['fit_lin']['rmse']:.4f})")
    for b, s in k["per_block"].items():
        print(f"  block {b}: mean {s['mean']:.4f} ms  min {s['min']:.4f}  max {s['max']:.4f}"
              f"  max/min {s['max_over_min']:.2f}  tok/s min at n={k['tok_s_minimum'][b][0]}")
    print(f"  parity tail max_abs_diff {k['max_abs_diff_tail']:.3e}; speedup over plain kernel"
          f" {k['speedup_min']:.2f}-{k['speedup_max']:.2f}x")
    print("  admission gain (fill block vs partial), median"
          f" {sorted(k['admission_gain'].values())[len(k['admission_gain']) // 2] * 100:.1f}%")
    print("\nparity block8 vs baseline: n  max_abs  max_rel  median_ulp  max_ulp  differing/total")
    for n, p in summary["parity_block8_vs_base"].items():
        print(f"  {n:3d}  {p['max_abs']:.3e}  {p['max_rel']:.3e}  {p['median_ulp']:10d}  {p['max_ulp']:7d}"
              f"  {p['differing']}/{p['total']}")
    bad = [n for n, p in summary["parity_block8_vs_base"].items() if n % 8 == 0 and p["differing"]]
    print(f"multiples of 8 with any differing logit: {bad}")


if __name__ == "__main__":
    sys.exit(main())
