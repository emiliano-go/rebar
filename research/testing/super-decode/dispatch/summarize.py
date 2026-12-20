"""Summarize interleaved perf JSONL: per config, min/median of each metric.

The machine is shared and loaded, so the mean is the scheduler, not the code.
The minimum is the run least disturbed by other processes; the median shows
how much spread that min is hiding.
"""
import json
import statistics
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by = {}
for r in rows:
    if r.get("exit") != 0:
        continue
    by.setdefault(r["config"], []).append(r)

def stat(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (0.0, 0.0)
    return (min(vals), statistics.median(vals))

hdr = f"{'config':12} {'thr':>3} {'n':>2} {'pref_ms_min':>11} {'pref_ms_med':>11} {'dec_ms_min':>10} {'dec_ms_med':>10} {'cpu_s_min':>9} {'rss_mb':>7}"
print(hdr)
print("-" * len(hdr))
for name, rs in by.items():
    pmin, pmed = stat([r["prefill_ms"] for r in rs])
    dmin, dmed = stat([r["decode_ms"] for r in rs])
    cmin, _ = stat([(r["user_s"] or 0) + (r["sys_s"] or 0) for r in rs])
    rss = stat([r["resident_mb"] for r in rs])[0]
    print(f"{name:12} {rs[0]['threads']:>3} {len(rs):>2} {pmin:>11.1f} {pmed:>11.1f} {dmin:>10.1f} {dmed:>10.1f} {cmin:>9.2f} {rss:>7.1f}")
