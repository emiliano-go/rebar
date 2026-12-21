#!/usr/bin/env python3
"""Finding 15 on the real served decoder (decoder-rs): pool share and the
fused MoE dispatch, CPU only.

Builds on the real Rust port of the arm, not the torch model, and answers the
two decoder-side questions the finding leaves open:

  share     what fraction of a decode step is the pool on the Rust path
            (the finding's 56.1% comes from torch and may include per-op
            dispatch)?  Profile lines (RB_PROFILE=1) give the pool segment
            against every other segment in the same step.
  fusion    do the fused grouped/batched MoE paths (RB_POOL_GROUP,
            RB_MOE_BATCH) change logits or speed?  Logits are compared bit
            for bit; speed is child CPU time, which the shared box cannot
            inflate the way it inflates wall time.  At decode batch 1 the
            grouped path is not even entered, so this is also measured on
            prefill, where it is.
  elision   RB_SKIP=1 removes the pool: the KL that elision would cost and
            the speed it would buy, on the served decoder.

Run from the worktree root after `cargo build --release --bins` in decoder-rs:

  TMPDIR=/data/agent-work/tmp .venv/bin/python \
    research/testing/super-decode/pool-elision/rust_pool_bench.py

The checkpoint dump is an untracked artifact of the main checkout; point at it
with REBAR_RS_DUMP when it is not at models/rebar-intent-v3d.pt.rs.bin.
"""
import json
import os
import resource
import statistics
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
DUMP = os.environ.get(
    "REBAR_RS_DUMP",
    os.path.join(REPO, "models", "rebar-intent-v3d.pt.rs.bin"))
BIN_DIR = os.environ.get("REBAR_RS_BIN_DIR", os.path.join(REPO, "decoder-rs",
                                                         "target", "release"))
LOGITS = os.path.join(BIN_DIR, "logits")
BENCH = os.path.join(BIN_DIR, "bench")
RESULTS = os.path.join(HERE, "results")

CONFIGS = {
    "default": {},
    "nogroup": {"RB_POOL_GROUP": "0"},
    "nobatch": {"RB_MOE_BATCH": "0"},
    "dense": {"RB_POOL_GROUP": "0", "RB_MOE_BATCH": "0"},
    "nopool": {"RB_SKIP": "1"},
}
TEXTS = [
    "add milk to my shopping list",
    "def f(x):\n    return x * 2 + 1\n",
    "the market opened lower after the central bank held rates steady",
]


def child_cpu(cmd, env):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ((after.ru_utime - before.ru_utime)
            + (after.ru_stime - before.ru_stime))


def tokens_of(text):
    return b"".join(int(b).to_bytes(2, "little") for b in text.encode())


def logits_of(text, extra):
    env = dict(os.environ, RB_THREADS="1", **extra)
    p = subprocess.run([LOGITS, DUMP, "1"], input=tokens_of(text),
                       capture_output=True, env=env)
    if p.returncode:
        raise SystemExit("logits failed: %s" % p.stderr.decode()[-400:])
    return np.frombuffer(p.stdout, dtype="<f4").reshape(-1, 260).astype(
        np.float64)


def profile_decode(extra, reps=5):
    """Pool microseconds and pool share of the decode step from RB_PROFILE."""
    pools, shares = [], []
    for _ in range(reps):
        env = dict(os.environ, RB_THREADS="1", RB_PROFILE="1", **extra)
        p = subprocess.run([LOGITS, DUMP, "1", "--bench", "200"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           env=env)
        pool = tot = 0
        for line in p.stderr.decode().splitlines():
            f = line.split()
            if len(f) == 10 and f[0] == "PROFILE" and f[2] == "1":
                seg = [int(v) for v in f[3:]]
                pool += seg[5]
                tot += sum(seg)
        pools.append(pool / 200)
        shares.append(pool / tot if tot else 0.0)
    return {"pool_us_per_token_med": statistics.median(pools),
            "pool_us_per_token_min": min(pools),
            "pool_share_med": statistics.median(shares)}


def main():
    for p in (DUMP, LOGITS, BENCH):
        if not os.path.exists(p):
            raise SystemExit("missing %s" % p)
    os.makedirs(RESULTS, exist_ok=True)
    res = {"dump": DUMP, "bin_dir": BIN_DIR,
           "loadavg": open("/proc/loadavg").read().strip().split()[:3]}

    # -- quality: logits of each config against the shipped path ----------
    print("[quality]")
    res["quality"] = {}
    base = {t: logits_of(t, {}) for t in TEXTS}
    for name, extra in CONFIGS.items():
        if name == "default":
            continue
        kls, t1s, maxd = [], [], 0.0
        for t in TEXTS:
            q = logits_of(t, extra)
            b = base[t]
            lp = b - np.log(np.exp(b - b.max(-1, keepdims=True)).sum(
                -1, keepdims=True)) - b.max(-1, keepdims=True)
            lq = q - np.log(np.exp(q - q.max(-1, keepdims=True)).sum(
                -1, keepdims=True)) - q.max(-1, keepdims=True)
            kls.append(float((np.exp(lp) * (lp - lq)).sum(-1).mean()))
            t1s.append(float((b.argmax(-1) == q.argmax(-1)).mean()))
            maxd = max(maxd, float(np.abs(b - q).max()))
        res["quality"][name] = {"kl": sum(kls) / len(kls),
                                "top1": sum(t1s) / len(t1s),
                                "max_abs_logit_diff": maxd,
                                "kl_per_text": kls}
        print("  %-8s KL %.6f  top1 %.4f  max|dlogit| %.3e" %
              (name, res["quality"][name]["kl"],
               res["quality"][name]["top1"], maxd))

    # -- speed: child CPU time (shared box inflates wall, not CPU) --------
    print("[speed]")
    res["speed"] = {}
    for name, extra in CONFIGS.items():
        env = dict(os.environ, RB_THREADS="1", **extra)
        dec = [child_cpu([LOGITS, DUMP, "1", "--bench", "200"], env)
               for _ in range(5)]
        pre = [child_cpu([BENCH, DUMP, "256", "16"], env) for _ in range(5)]
        res["speed"][name] = {
            "decode200_cpu_s_med": statistics.median(dec),
            "decode200_cpu_s_min": min(dec),
            "bench_cpu_s_med": statistics.median(pre),
            "bench_cpu_s_min": min(pre),
            **profile_decode(extra),
        }
        print("  %-8s decode cpu %.4f s  bench cpu %.4f s  pool %.0f us "
              "(%.1f%% of step)" %
              (name, res["speed"][name]["decode200_cpu_s_med"],
               res["speed"][name]["bench_cpu_s_med"],
               res["speed"][name]["pool_us_per_token_med"],
               100 * res["speed"][name]["pool_share_med"]))

    out = os.path.join(RESULTS, "rust_results.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
