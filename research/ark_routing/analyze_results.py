"""Aggregate run_experiments.py / rebar_probe.py outputs into markdown tables.

Usage: python analyze_results.py results_synth.json results_bytelm.json
"""
from __future__ import annotations

import json
import statistics
import sys


def fmt(v, n=3):
    if isinstance(v, float):
        return f"{v:.{n}f}"
    return str(v)


def summarize(rows: list[dict]) -> str:
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if "error" in r:
            continue
        groups.setdefault((r["task"], r["variant"]), []).append(r)
    out = []
    for task in sorted({k[0] for k in groups}):
        out.append(f"\n### {task}\n")
        out.append("| variant | params | acc | ppl | retention | KV+state scalars | latency ms |")
        out.append("|---|---|---|---|---|---|---|")
        for (t, v), rs in groups.items():
            if t != task:
                continue
            def mean(key):
                xs = [r[key] for r in rs if r.get(key) is not None]
                return statistics.mean(xs) if xs else float("nan")
            def sd(key):
                xs = [r[key] for r in rs if r.get(key) is not None]
                return statistics.pstdev(xs) if len(xs) > 1 else 0.0
            out.append(
                f"| {v} | {rs[0]['params']} | {mean('accuracy'):.3f}±{sd('accuracy'):.3f} | "
                f"{mean('perplexity'):.2f} | {mean('retention'):.3f} | "
                f"{mean('total_scalars'):.0f} | {mean('latency_ms_median'):.1f} |")
        # routing detail for ark variants
        for (t, v), rs in groups.items():
            if t != task or not v.startswith("ark"):
                continue
            rets = [r.get("retention_per_layer") for r in rs if r.get("retention_per_layer")]
            if not rets:
                continue
            n = len(rets[0])
            per = [statistics.mean(r[i] for r in rets) for i in range(n)]
            ent = statistics.mean(r["retention_entropy"] for r in rs if "retention_entropy" in r)
            f16 = [r["f16"] for r in rs if r.get("f16")]
            line = (f"\n- `{v}` per-layer retention: " + " ".join(f"{x:.2f}" for x in per)
                    + f" (entropy {ent:.3f})")
            if f16:
                fp = statistics.mean(x["fp16"]["max_abs_diff"] for x in f16)
                nan = max(x["fp16"]["nan_frac"] for x in f16)
                bf = statistics.mean(x["bf16"]["max_abs_diff"] for x in f16)
                agree = statistics.mean(x["bf16"]["top1_agree"] for x in f16)
                line += (f"; f16 max|Δlogit| {fp:.3f} (nan {nan:.2f}), bf16 {bf:.3f}"
                         f" (top1 agree {agree:.3f})")
            out.append(line)
    return "\n".join(out)


def probe_summary(path: str) -> str:
    r = json.load(open(path))
    xs = r["router_probe"]
    aucs = [x["auc"] for x in xs]
    lines = [f"\n### router probe ({path})",
             f"- AUC {statistics.mean(aucs):.3f} (min {min(aucs):.3f}, max {max(aucs):.3f}); "
             f"base rate {xs[0]['base_rate']:.3f}; precision@10% "
             f"{statistics.mean(x['precision_at_10'] for x in xs):.3f}",
             "", "| layer | mass@10% | cos@10% | mass@50% | cos@50% | top10 mass | eff keys |",
             "|---|---|---|---|---|---|---|"]
    for l in r["per_layer"]:
        lines.append(f"| {l['layer']} | {l['oracle_mass@0.1']:.2f} | {l['oracle_cos@0.1']:.2f} | "
                     f"{l['oracle_mass@0.5']:.2f} | {l['oracle_cos@0.5']:.2f} | "
                     f"{l['top10_mass_frac']:.2f} | {l['effective_keys']:.1f}/{l['n_keys']} |")
    m = [x for x in r["memory"] if x["ctx"] == 32768][0]
    lines.append(f"\nMemory at Rebar geometry: at 32K, full KV {m['full_kv']:,} scalars vs Ark "
                 f"{m['ark_total']:,} ({m['ratio']:.1f}x); crossover {m['crossover_ctx']:.0f} bytes.")
    return "\n".join(lines)


if __name__ == "__main__":
    rows = []
    for p in sys.argv[1:]:
        if p.endswith(".json") and "probe" in p:
            print(probe_summary(p))
        else:
            rows.extend(json.load(open(p)))
    if rows:
        print(summarize(rows))
