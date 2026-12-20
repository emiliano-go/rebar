#!/usr/bin/env python3
"""Analyze the specgate measurements for finding 03.

Inputs (all produced by specgate on the real Rebar decoder + real weights):
  cost-f32-t1.txt  single-thread CPU-time cost curve, f32
  cost-f16-t1.txt  same at n=1 with REBAR_RS_F16=1
  acceptance.txt   prompt-lookup acceptance on 5 real prompts

Output: a printed summary and summary.json. No model outputs are invented:
every number is either read from those files or arithmetic on them.
"""
import json
import statistics as st

HERE = __file__.rsplit("/", 1)[0]


def curve(path):
    t = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        t[int(p[0])] = float(p[2])  # band CPU ms
    return t


def main():
    t = curve(f"{HERE}/cost-f32-t1.txt")
    t16 = curve(f"{HERE}/cost-f16-t1.txt")
    ns = list(range(8, 65))
    mx, my = st.mean(ns), st.mean([t[n] for n in ns])
    c = sum((n - mx) * (t[n] - my) for n in ns) / sum((n - mx) ** 2 for n in ns)
    a = my - c * mx
    out = {
        "t_ms": {str(n): t[n] for n in (1, 2, 3, 4, 5, 8, 9, 16, 32, 64)},
        "fit_8_64": {"a_ms": a, "c_ms_per_row": c, "ridge_rows": a / c},
        "compute_share_at_64": c * 64 / t[64],
        "f16_t1_ms": t16[1],
        "f32_t1_ms": t[1],
        "f16_speedup_t1": t[1] / t16[1],
        "verify_band_over_token_major": {
            f"K={k}": t[k + 1] / ((k + 1) * t[1]) for k in (2, 4, 8)
        },
        "per_row_ms": {str(n): t[n] / n for n in (1, 4, 8, 16, 32, 64)},
    }

    acc = []
    for line in open(f"{HERE}/acceptance.txt"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        acc.append(
            {
                "prompt": int(p[0]),
                "k": int(p[1]),
                "drafted": int(p[3]),
                "accepted": int(p[4]),
                "alpha": float(p[5]),
                "parity": p[8] == "true",
            }
        )
    out["acceptance"] = acc
    alphas = [x["alpha"] for x in acc]
    out["alpha_median"] = st.median(alphas)
    out["parity_all"] = all(x["parity"] for x in acc)

    # R = 1 speedup from measured cost + measured acceptance.
    def e(alpha, k):
        return (1 - alpha ** (k + 1)) / (1 - alpha)

    def band(n, cap=64):
        if n <= cap:
            return t[n]
        return ((n + cap - 1) // cap) * t[cap]

    r1 = {}
    for k in (2, 4, 8):
        a_med = st.median([x["alpha"] for x in acc if x["k"] == k])
        draft = 0.05 * k * t[1]
        r1[f"K={k}"] = {
            "alpha_median": a_med,
            "speedup_at_median_alpha": e(a_med, k) * t[1] / (band(k + 1) + draft),
            "speedup_at_alpha_0.5": e(0.5, k) * t[1] / (band(k + 1) + draft),
            "speedup_at_alpha_0.8": e(0.8, k) * t[1] / (band(k + 1) + draft),
        }
    out["R1_speedup"] = r1

    # Serving rows: baseline and verify both on the measured curve.
    proj = {}
    for alpha in (0.5, 0.8):
        for rows in (1, 8, 16, 32, 64, 128):
            for k in (2, 4, 8):
                draft = 0.05 * k * t[1]
                v = band(rows * (k + 1))
                proj[f"a{alpha}_R{rows}_K{k}"] = {
                    "E_tokens": e(alpha, k),
                    "before_packing": e(alpha, k) * rows * t[1] / (v + draft),
                    "after_packing": e(alpha, k) * band(rows) / (v + draft),
                    "gate_after": e(alpha, k) * band(rows) > v + draft,
                }
    out["rows_projection"] = proj

    print(json.dumps(out, indent=1))
    with open(f"{HERE}/summary.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
