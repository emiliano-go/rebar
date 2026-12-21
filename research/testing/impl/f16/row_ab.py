#!/usr/bin/env python3
"""Row-count sweep for the adaptive precision policy.

Runs one configuration per process invocation (rowgate), so each cap is
measured with its own pool, caches and RSS. Fits T(n) = a + c n to the warm
p50 for each precision, solves the crossover, and compares every f16 row set
to the f32 one: top-1 flips, max abs drift and KL.

usage: row_ab.py --bin ROWGATE --weights DUMP --out DIR
       [--rows 8,16,20,24,28,32,64] [--reps 40] [--threads 8]
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys

VOCAB = 260
CONFIGS = {
    "f32": {},
    "f16": {"REBAR_RS_F16": "1"},
    "f16m": {"REBAR_RS_F16": "1", "RB_F16_MATMAT": "0"},
    "auto24": {"REBAR_RS_F16": "auto", "RB_F16_MAX_ROWS": "24"},
}
KEEP_ENV = ("PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "RB_WINDOW", "RB_POOL",
            "RB_GEMM", "RB_MATMAT_BLOCK8", "OMP_NUM_THREADS")


def run(bin_path, weights, rows, reps, threads, env, logits_path):
    e = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
    e.update(env)
    e["RB_THREADS"] = str(threads)
    cmd = ["taskset", "-c", f"0-{threads - 1}", bin_path, weights, str(rows),
           str(reps), logits_path]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e)
    if p.returncode != 0:
        sys.exit(f"{env} rows={rows}: exit {p.returncode}: {p.stderr.decode()[-500:]}")
    return json.loads(p.stdout.decode().strip().splitlines()[-1])


def read_logits(path):
    raw = open(path, "rb").read()
    vals = struct.unpack("<%df" % (len(raw) // 4), raw)
    return [list(vals[i:i + VOCAB]) for i in range(0, len(vals), VOCAB)]


def log_softmax(row):
    m = max(row)
    lse = m + math.log(sum(math.exp(v - m) for v in row))
    return [v - lse for v in row]


def parity(base, var):
    out = []
    for b, v in zip(base, var):
        lb, lv = log_softmax(b), log_softmax(v)
        pb = [math.exp(x) for x in lb]
        out.append({
            "top1_agree": max(range(len(b)), key=b.__getitem__)
            == max(range(len(v)), key=v.__getitem__),
            "max_abs": max(abs(x - y) for x, y in zip(b, v)),
            "kl": sum(p * (x - y) for p, x, y in zip(pb, lb, lv)),
        })
    return {
        "rows": len(out),
        "top1_agree": sum(o["top1_agree"] for o in out),
        "max_abs": max(o["max_abs"] for o in out),
        "kl_mean": sum(o["kl"] for o in out) / len(out),
        "kl_max": max(o["kl"] for o in out),
    }


def fit(xs, ys):
    """Least-squares T = a + c n."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - c * mx, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="8,16,20,24,28,32,64")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--configs", default="f32,f16")
    ap.add_argument("--interleave", action="store_true",
                    help="alternate configurations within each row count")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = [int(r) for r in args.rows.split(",")]
    names = args.configs.split(",")

    results = {name: {} for name in names}
    for name in names:
        if name not in CONFIGS:
            sys.exit(f"unknown config {name}")

    def one(name, n):
        lp = os.path.join(args.out, f"logits-{name}-n{n}.f32")
        r = run(args.bin, args.weights, n, args.reps, args.threads,
                CONFIGS[name], lp)
        r["logits"] = lp
        results[name][n] = r
        print(json.dumps({"config": name, **r}), flush=True)

    if args.interleave:
        for n in rows:
            for name in names:
                one(name, n)
    else:
        for name in names:
            for n in rows:
                one(name, n)

    # Crossover from the fitted warm CPU-time curves: wall time on a loaded
    # box measures the neighbours, CPU time measures this decoder's work.
    if "f32" in results and "f16" in results:
        a32, c32 = fit(rows, [results["f32"][n]["cpu_p50_ms"] for n in rows])
        a16, c16 = fit(rows, [results["f16"][n]["cpu_p50_ms"] for n in rows])
        cross = (a16 - a32) / (c32 - c16) if c32 != c16 else float("nan")
        print(json.dumps({
            "fit_f32": {"a": a32, "c": c32},
            "fit_f16": {"a": a16, "c": c16},
            "crossover_rows": cross,
            "cpu_ratios": {n: results["f16"][n]["cpu_p50_ms"] / results["f32"][n]["cpu_p50_ms"]
                           for n in rows},
            "wall_ratios": {n: results["f16"][n]["p50_ms"] / results["f32"][n]["p50_ms"]
                            for n in rows},
        }))

    # Parity of every f16 row set against f32.
    if "f32" in results and "f16" in results:
        par = {}
        for n in rows:
            par[n] = parity(read_logits(results["f32"][n]["logits"]),
                            read_logits(results["f16"][n]["logits"]))
            print(json.dumps({"parity_n": n, **par[n]}))
        with open(os.path.join(args.out, "parity.json"), "w") as f:
            json.dump(par, f, indent=1)

    with open(os.path.join(args.out, "row-sweep.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
