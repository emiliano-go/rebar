#!/usr/bin/env python3
"""Parse the per-band-budget logs and emit the tables used in README.md.

All inputs are the raw logs written by run.sh; nothing is re-simulated.
Medians are over the repetitions of one configuration.
"""
import glob
import os
import re
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

BAND_RE = re.compile(r"^BAND (\d+) (\d+) (\d+) ((?:\d+ ){6}\d+)$")
PERF_RE = re.compile(r"^\s*([\d,]+)\s+(l2_cache_req_stat\.ic_dc_(?:miss|hit)_in_l2|instructions|cycles):u")
PROBE_RE = re.compile(
    r"^PROBE ctx=(\d+) layer=(\d+) mode=(\w+) l1=([\d.]+) max=([\d.]+) kl=([\d.]+) "
    r"top1_same=(\d+)/(\d+) dmargin=([\d.]+)"
)
BASE_RE = re.compile(r"^BASE row=(\d+) top1=(\d+) margin=(-?[\d.]+)")
SUM_RE = re.compile(
    r"^SUMMARY ctx=(\d+) decode=(\d+) prefill_ms=([\d.]+) decode_ms=([\d.]+) "
    r"prefill_ms_per_byte=([\d.]+) decode_ms_per_byte=([\d.]+)"
)
THREADS = [1, 2, 4, 8]
CTXS = [512, 2048]
SECTIONS = ["pre", "attn", "out", "bank", "ffn", "pool"]


def time_prefix():
    """The interleaved second pass when it exists, else the first pass."""
    return "timeB" if glob.glob(os.path.join(LOGS, "timeB-*.err")) else "time"


def med(xs):
    return st.median(xs) if xs else float("nan")


def parse_band(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            m = BAND_RE.match(line.strip())
            if m:
                t0, n, li = int(m.group(1)), int(m.group(2)), int(m.group(3))
                vals = [int(v) for v in m.group(4).split()]
                rows.append((t0, n, li, *vals))
    return rows


def summarize_time():
    # (ctx, threads) -> phase -> layer -> [total_us per rep]
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    # (ctx, threads) -> phase -> layer -> section -> [us per rep]
    sec = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    prefix = time_prefix()
    for T in THREADS:
        for C in CTXS:
            for R in range(1, 6):
                p = os.path.join(LOGS, f"{prefix}-c{C}-t{T}-r{R}.err")
                if not os.path.exists(p):
                    continue
                per = defaultdict(lambda: defaultdict(int))
                per_sec = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
                for t0, n, li, pre, attn, out, bank, ffn, pool, total in parse_band(p):
                    phase = "prefill" if t0 < C else "decode"
                    per[phase][li] += total
                    for name, v in zip(SECTIONS, (pre, attn, out, bank, ffn, pool)):
                        per_sec[phase][li][name] += v
                for phase, layers in per.items():
                    for li, us in layers.items():
                        acc[(C, T)][phase][li].append(us)
                        for name in SECTIONS:
                            sec[(C, T)][phase][li][name].append(per_sec[phase][li][name])
    rows = []
    for (C, T), phases in sorted(acc.items()):
        for phase in ("prefill", "decode"):
            layers = phases.get(phase, {})
            totals = {li: med(v) for li, v in layers.items()}
            s = sum(totals.values())
            for li in sorted(totals):
                rows.append((C, T, phase, li, totals[li], totals[li] / s if s else 0.0))
    with open(os.path.join(DATA, "time_share.csv"), "w") as f:
        f.write("ctx,threads,phase,layer,us_median,share\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.1f},{r[5]:.4f}\n")
    return acc, rows, sec


def print_time(acc, rows, sec):
    print(f"\n## A. Per-band time share (1 thread, median of reps, source {time_prefix()})")
    for C in CTXS:
        for phase in ("prefill", "decode"):
            sel = [r for r in rows if r[0] == C and r[1] == 1 and r[2] == phase]
            if not sel:
                continue
            tot = sum(r[4] for r in sel)
            shares = ", ".join(f"L{r[3]}={100*r[5]:.1f}%" for r in sel)
            mx = max(r[4] for r in sel)
            md = med([r[4] for r in sel])
            print(f"ctx={C} {phase:7s} total={tot/1000:.1f} ms  max/median={mx/md:.2f}x  {shares}")

    print("\n## A1. Section share per band (1 thread, prefill, median)")
    for C in CTXS:
        print(f"ctx={C}:")
        for li in range(8):
            parts = []
            tot = 0.0
            for name in SECTIONS:
                vals = sec[(C, 1)]["prefill"][li][name]
                v = med(vals)
                parts.append((name, v))
                tot += v
            txt = " ".join(f"{n}={100*v/tot:.1f}%" for n, v in parts)
            print(f"  L{li}: {txt}")

    print("\n## A2. Thread scaling per band (median time, prefill 512/2048)")
    for C in CTXS:
        for phase in ("prefill", "decode"):
            print(f"ctx={C} {phase}:")
            for li in range(8):
                vals = {}
                for T in THREADS:
                    v = [r[4] for r in rows if r[0] == C and r[1] == T and r[2] == phase and r[3] == li]
                    vals[T] = v[0] if v else float("nan")
                sp = ", ".join(f"T{T}={vals[T]/1000:.2f}ms" for T in THREADS)
                print(f"  L{li}: {sp}  speedup1->8={vals[1]/vals[8] if vals[8] else float('nan'):.2f}x")

    print("\n## A3. Best per-band thread count vs uniform 8 (median time)")
    for C in CTXS:
        for phase in ("prefill", "decode"):
            gain = 0.0
            uni = 0.0
            picks = []
            for li in range(8):
                vals = {}
                for T in THREADS:
                    v = [r[4] for r in rows if r[0] == C and r[1] == T and r[2] == phase and r[3] == li]
                    vals[T] = v[0] if v else float("nan")
                best = min(vals, key=lambda T: vals[T])
                picks.append(f"L{li}:T{best}")
                uni += vals[8]
                gain += vals[8] - vals[best]
            print(
                f"ctx={C} {phase}: uniform8={uni/1000:.2f}ms best-per-band={ (uni-gain)/1000:.2f}ms "
                f"gain={100*gain/uni:.1f}%  picks={' '.join(picks)}"
            )


def parse_perf(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = PERF_RE.match(line)
            if m:
                key = m.group(2).split(".")[-1].replace("_in_l2", "")
                out[key] = int(m.group(1).replace(",", ""))
    return out


def summarize_l2():
    rows = []
    for C in CTXS:
        base = defaultdict(list)
        for R in (1, 2, 3):
            p = os.path.join(LOGS, f"l2band99-c{C}-r{R}.err")
            if os.path.exists(p):
                d = parse_perf(p)
                for k in ("ic_dc_miss", "ic_dc_hit", "instructions", "cycles"):
                    base[k].append(d.get(k, 0))
        bmiss = med(base["ic_dc_miss"])
        bins = med(base["instructions"])
        for L in range(8):
            miss, instr, hit = [], [], []
            for R in (1, 2, 3):
                p = os.path.join(LOGS, f"l2band{L}-c{C}-r{R}.err")
                if not os.path.exists(p):
                    continue
                d = parse_perf(p)
                miss.append(d.get("ic_dc_miss", 0) - bmiss)
                instr.append(d.get("instructions", 0) - bins)
                hit.append(d.get("ic_dc_hit", 0))
            rows.append((C, L, med(miss), min(miss), max(miss), med(instr)))
        full_m, full_h = [], []
        for R in (1, 2, 3):
            p = os.path.join(LOGS, f"l2full-c{C}-r{R}.err")
            if os.path.exists(p):
                d = parse_perf(p)
                full_m.append(d.get("ic_dc_miss", 0))
                full_h.append(d.get("ic_dc_hit", 0))
        rows.append((C, -1, med(full_m), min(full_m), max(full_m), med(full_h)))
        rows.append((C, -2, bmiss, min(base["ic_dc_miss"]), max(base["ic_dc_miss"]), bins))
    with open(os.path.join(DATA, "l2_bands.csv"), "w") as f:
        f.write("ctx,layer,miss_median,miss_min,miss_max,instr_median\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.0f},{r[3]},{r[4]},{r[5]}\n")
    return rows


def print_l2(rows):
    print("\n## B. L2 misses (1 thread; band value = band run minus empty-stack run)")
    for C in CTXS:
        print(f"ctx={C}:")
        full = [r for r in rows if r[0] == C and r[1] == -1][0]
        base = [r for r in rows if r[0] == C and r[1] == -2][0]
        bands = [r for r in rows if r[0] == C and r[1] >= 0]
        print(f"  empty stack: misses={base[2]:,.0f}")
        rate = 100.0 * full[5] / (full[5] + full[2]) if full[5] + full[2] else 0.0
        print(
            f"  full run:    misses={full[2]:,.0f} hits={full[5]:,.0f} L2 hit rate={rate:.1f}%"
        )
        s = sum(r[2] for r in bands)
        for r in bands:
            print(
                f"  L{r[1]}: misses={r[2]:,.0f} [{r[3]:,}-{r[4]:,}] "
                f"share={100*r[2]/s:.1f}% instr={r[5]:,.0f}"
            )
        print(f"  sum of bands={s:,.0f} ({100*s/full[2]:.1f}% of full run's misses)")


def summarize_probe():
    agg = defaultdict(lambda: defaultdict(list))
    base = defaultdict(lambda: defaultdict(list))
    for C in CTXS:
        for M in ("probe", "probe-skip"):
            for R in (1, 2):
                p = os.path.join(LOGS, f"{M}-c{C}-r{R}.out")
                if not os.path.exists(p):
                    continue
                for line in open(p, errors="replace"):
                    m = PROBE_RE.match(line.strip())
                    if m:
                        key = (C, m.group(3), int(m.group(2)))
                        agg[key]["l1"].append(float(m.group(4)))
                        agg[key]["max"].append(float(m.group(5)))
                        agg[key]["kl"].append(float(m.group(6)))
                        agg[key]["same"].append(
                            int(m.group(7)) / int(m.group(8))
                        )
                        agg[key]["dmargin"].append(float(m.group(9)))
                    mb = BASE_RE.match(line.strip())
                    if mb:
                        base[C][int(mb.group(1))].append((int(mb.group(2)), float(mb.group(3))))
    rows = []
    for (C, mm, li), v in agg.items():
        rows.append(
            (
                C,
                mm,
                li,
                med(v["l1"]),
                med(v["max"]),
                med(v["kl"]),
                med(v["same"]),
                med(v["dmargin"]),
            )
        )
    with open(os.path.join(DATA, "probe.csv"), "w") as f:
        f.write("ctx,mode,layer,l1,max,kl,top1_same_rate,dmargin\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.4f},{r[5]:.5f},{r[6]:.3f},{r[7]:.4f}\n")
    return rows, base


def print_probe(rows, base):
    print("\n## C. Margin sensitivity (1 thread, median of 2)")
    for C in CTXS:
        bm = [st.median([m for _, m in v]) for _, v in sorted(base[C].items())]
        print(f"ctx={C} baseline margins per row: " + ", ".join(f"{m:.3f}" for m in bm))
        for M in ("F16", "Skip"):
            sel = [r for r in rows if r[0] == C and r[1] == M]
            if not sel:
                continue
            print(f"  {M}:")
            for r in sorted(sel, key=lambda r: r[4]):
                print(
                    f"    L{r[2]}: max={r[4]:.4f} l1={r[3]:.4f} kl={r[5]:.3e} "
                    f"dmargin={r[7]:.4f} top1_same={100*r[6]:.0f}%"
                )
            low = sorted(sel, key=lambda r: r[4])[:2]
            print(f"    lowest-sensitivity quartile: L{low[0][2]}, L{low[1][2]}")


def summarize_f16():
    # Paired A/B runs: f32 and f16 alternate back to back in one loop.
    agg = defaultdict(lambda: {"pre32": [], "dec32": [], "pre16": [], "dec16": [], "rp": [], "rd": []})
    for C in CTXS:
        for R in range(1, 6):
            vals = {}
            for M in ("f32", "f16"):
                p = os.path.join(LOGS, f"ab-{M}-c{C}-r{R}.out")
                if not os.path.exists(p):
                    continue
                for line in open(p, errors="replace"):
                    m = SUM_RE.match(line.strip())
                    if m:
                        vals[M] = (float(m.group(5)), float(m.group(6)))
            if len(vals) == 2:
                a = agg[C]
                a["pre32"].append(vals["f32"][0])
                a["dec32"].append(vals["f32"][1])
                a["pre16"].append(vals["f16"][0])
                a["dec16"].append(vals["f16"][1])
                a["rp"].append(vals["f32"][0] / vals["f16"][0])
                a["rd"].append(vals["f32"][1] / vals["f16"][1])
    with open(os.path.join(DATA, "f16_global.csv"), "w") as f:
        f.write("ctx,f32_prefill_ms_per_byte,f16_prefill_ms_per_byte,f32_decode_ms_per_byte,f16_decode_ms_per_byte\n")
        for C in sorted(agg):
            a = agg[C]
            f.write(
                f"{C},{med(a['pre32']):.3f},{med(a['pre16']):.3f},"
                f"{med(a['dec32']):.3f},{med(a['dec16']):.3f}\n"
            )
    return agg


def print_f16(agg):
    print("\n## D. Global f16 weights vs f32 (1 thread, paired, ms/byte, median of 5)")
    for C in CTXS:
        if C not in agg:
            continue
        a = agg[C]
        print(
            f"ctx={C}: f32 prefill={med(a['pre32']):.3f} decode={med(a['dec32']):.3f} | "
            f"f16 prefill={med(a['pre16']):.3f} decode={med(a['dec16']):.3f} | "
            f"speedup prefill={med(a['rp']):.2f}x decode={med(a['rd']):.2f}x"
        )


def main():
    acc, rows, sec = summarize_time()
    print_time(acc, rows, sec)
    l2 = summarize_l2()
    print_l2(l2)
    prows, base = summarize_probe()
    print_probe(prows, base)
    f16 = summarize_f16()
    print_f16(f16)


if __name__ == "__main__":
    main()
