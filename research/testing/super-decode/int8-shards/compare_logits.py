#!/usr/bin/env python3
"""Compare two raw logits files written by decoder-rs logits (n x VOCAB f32 LE).

usage: compare_logits.py BASE.f32 CAND.f32 [--json OUT.json] [--label NAME]
"""
import argparse
import json
import math
import struct
import sys

VOCAB = 260


def read_f32(path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % 4:
        sys.exit(f"{path}: {len(raw)} bytes is not f32-aligned")
    vals = struct.unpack("<%df" % (len(raw) // 4), raw)
    if len(vals) % VOCAB:
        sys.exit(f"{path}: {len(vals)} values is not a multiple of {VOCAB}")
    n = len(vals) // VOCAB
    return [vals[i * VOCAB:(i + 1) * VOCAB] for i in range(n)]


def ulp_dist(a, b):
    ia = struct.unpack("<i", struct.pack("<f", a))[0]
    ib = struct.unpack("<i", struct.pack("<f", b))[0]
    # map sign-magnitude to monotone integers
    if ia < 0:
        ia = 0x80000000 - ia
    if ib < 0:
        ib = 0x80000000 - ib
    return abs(ia - ib)


def log_softmax(v):
    m = max(v)
    lse = m + math.log(sum(math.exp(x - m) for x in v))
    return [x - lse for x in v]


def kl(p, q):
    # p, q are log-probabilities
    return sum(math.exp(a) * (a - b) for a, b in zip(p, q))


def top1(v):
    best = 0
    for i in range(1, len(v)):
        if v[i] > v[best]:
            best = i
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--json")
    ap.add_argument("--label", default="cand")
    args = ap.parse_args()

    base = read_f32(args.base)
    cand = read_f32(args.cand)
    if len(base) != len(cand):
        sys.exit(f"length mismatch: {len(base)} vs {len(cand)} vectors")

    total = 0
    exact = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    top1_agree = 0
    kls = []
    kls_rev = []
    per_vec = []
    for i, (b, c) in enumerate(zip(base, cand)):
        for x, y in zip(b, c):
            total += 1
            if struct.pack("<f", x) == struct.pack("<f", y):
                exact += 1
            d = abs(x - y)
            if d > max_abs:
                max_abs = d
            if x != 0.0:
                max_rel = max(max_rel, d / abs(x))
            max_ulp = max(max_ulp, ulp_dist(x, y))
        agree = top1(b) == top1(c)
        top1_agree += agree
        lb = log_softmax(b)
        lc = log_softmax(c)
        k = kl(lb, lc)
        kr = kl(lc, lb)
        kls.append(k)
        kls_rev.append(kr)
        per_vec.append({"i": i, "kl": k, "kl_rev": kr, "top1_agree": agree,
                        "max_abs": max(abs(x - y) for x, y in zip(b, c))})

    kls_sorted = sorted(kls)
    out = {
        "label": args.label,
        "vectors": len(base),
        "values": total,
        "exact": exact,
        "exact_frac": exact / total,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "max_ulp": max_ulp,
        "top1_agree": top1_agree,
        "top1_frac": top1_agree / len(base),
        "kl_mean": sum(kls) / len(kls),
        "kl_max": max(kls),
        "kl_p95": kls_sorted[int(0.95 * (len(kls) - 1))],
        "kl_rev_mean": sum(kls_rev) / len(kls_rev),
        "kl_rev_max": max(kls_rev),
        "per_vector": per_vec,
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_vector"}, indent=1))


if __name__ == "__main__":
    main()
