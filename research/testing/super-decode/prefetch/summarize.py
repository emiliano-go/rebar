#!/usr/bin/env python3
"""Summarize the prefetch CSVs written by run_prefetch.sh.

  summarize.py perf <base.csv> <run.csv> <decode_bytes>
  summarize.py timing <run.csv>

perf:   median of each event per variant, minus the median decode=0 baseline,
        then L2 demand-miss rate and per-byte cycles/instructions.
timing: median wall and CPU ms/byte per variant, ratio to `off`, and the set
        of checksums (one set means every variant is bit-identical).
"""
import re
import statistics
import sys

EVENTS = (
    "cycles",
    "instructions",
    "l2_cache_accesses_from_dc_misses",
    "l2_cache_misses_from_dc_misses",
    "l2_cache_hits_from_dc_misses",
    "l2_cache_hits_from_l2_hwpf",
)


def read_perf(path):
    """variant -> {event -> [counts]}"""
    out = {}
    cur = None
    for line in open(path):
        m = re.match(r"variant=(\S+) rep=(\d+)", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {e: [] for e in EVENTS})
            continue
        parts = line.strip().split(",")
        if cur and len(parts) >= 3 and parts[0].isdigit():
            ev = parts[2].removesuffix(":u")
            if ev in out[cur]:
                out[cur][ev].append(int(parts[0]))
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "perf":
        base = read_perf(sys.argv[2])
        run = read_perf(sys.argv[3])
        decode = int(sys.argv[4])
        b = {e: statistics.median(base["off"][e]) for e in EVENTS}
        print(f"baseline decode=0 medians: {b}")
        print(
            f"{'variant':10} {'n':>2} {'cyc/B':>10} {'instr/B':>10} {'L2acc/B':>9} "
            f"{'L2miss/B':>9} {'L2 miss%':>8} {'d miss%':>8} {'cyc vs off':>10}"
        )
        off_cyc = None
        for v, ev in run.items():
            med = {e: statistics.median(ev[e]) for e in EVENTS}
            d = {e: max(med[e] - b[e], 0) for e in EVENTS}
            miss = 100.0 * d["l2_cache_misses_from_dc_misses"] / max(
                d["l2_cache_accesses_from_dc_misses"], 1
            )
            if off_cyc is None:
                off_cyc = d["cycles"]
            print(
                f"{v:10} {len(ev['cycles']):2d} {d['cycles']/decode:10.0f} "
                f"{d['instructions']/decode:10.0f} "
                f"{d['l2_cache_accesses_from_dc_misses']/decode:9.0f} "
                f"{d['l2_cache_misses_from_dc_misses']/decode:9.0f} "
                f"{100.0*d['l2_cache_misses_from_dc_misses']/max(d['l2_cache_accesses_from_dc_misses'],1):8.2f} "
                f"{miss:8.2f} {d['cycles']/off_cyc:10.3f}"
            )
    else:
        rows = {}
        for line in open(sys.argv[2]):
            m = re.search(
                r"variant=(\S+) .*ms_per_byte=([\d.]+).*cpu_ms_per_byte=([\d.]+) checksum=(\w+)",
                line,
            )
            if m:
                v, wall, cpu, ck = m.groups()
                rows.setdefault(v, []).append((float(wall), float(cpu), ck))
        base = statistics.median(c[1] for c in rows["off"])
        print(f"{'variant':10} {'n':>2} {'cpu_med':>8} {'cpu vs off':>10} {'wall_med':>9} checksums")
        for v, c in rows.items():
            cpu = statistics.median(x[1] for x in c)
            wall = statistics.median(x[0] for x in c)
            print(
                f"{v:10} {len(c):2d} {cpu:8.4f} {cpu/base:10.3f} {wall:9.2f} "
                f"{sorted(set(x[2] for x in c))}"
            )


if __name__ == "__main__":
    main()
