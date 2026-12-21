#!/usr/bin/env python3
"""Parse the raw servegate and serving_bench outputs into one summary.

Writes summary.json and the markdown tables used by REPORT.md, so every number
in the report comes from a file rather than from transcription.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")


def parse_cost(path):
    mode = os.path.basename(path)[len("cost-"):-len(".txt")]
    rows = []
    meta = {}
    for line in open(path):
        line = line.strip()
        if line.startswith("# f16="):
            parts = dict(p.split("=", 1) for p in line[2:].split() if "=" in p)
            meta = {"f16": parts.get("f16", '""').strip('"'),
                    "threads": parts.get("threads", "")}
        elif line.startswith("# rss_peak_mb"):
            p = line.split()
            meta["rss_peak_mb"] = float(p[2])
            meta["rss_now_mb"] = float(p[4])
        elif line and not line.startswith("#"):
            v = line.split()
            rows.append({
                "n": int(v[0]),
                "wall_ms": float(v[1]),
                "cpu_ms": float(v[2]),
                "cpu_ms_per_row": float(v[3]),
                "serial_cpu_ms": float(v[4]),
                "speedup_vs_serial": float(v[5]),
                "max_logit_diff": float(v[6]),
                "argmax_agree": v[7],
                "rows_per_s_cpu": float(v[8]),
            })
    return mode, {"meta": meta, "rows": rows}


def parse_serving(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main():
    summary = {"cost": {}, "serving": [], "parity": {}}
    for path in sorted(glob.glob(os.path.join(RAW, "cost-*.txt"))):
        mode, rec = parse_cost(path)
        summary["cost"][mode] = rec
    serving_path = os.path.join(RAW, "serving.jsonl")
    if os.path.exists(serving_path):
        summary["serving"] = parse_serving(serving_path)
    for path in sorted(glob.glob(os.path.join(RAW, "parity-*.txt"))):
        n = os.path.basename(path)[len("parity-"):-len(".txt")]
        for line in open(path):
            if line.startswith("# parity"):
                kv = {}
                for part in line[2:].split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        kv[k] = v
                summary["parity"][n] = kv
    with open(os.path.join(HERE, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)

    lines = ["### Kernel multi-row step (servegate, real decoder)", "",
             "| mode | n | wall ms | CPU ms | CPU ms/row | serial CPU ms | speedup vs serial | rows/s (CPU) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, rec in summary["cost"].items():
        for r in rec["rows"]:
            lines.append("| %s | %d | %.2f | %.2f | %.3f | %s | %s | %.0f |" % (
                mode, r["n"], r["wall_ms"], r["cpu_ms"], r["cpu_ms_per_row"],
                "-" if r["serial_cpu_ms"] != r["serial_cpu_ms"] else "%.2f" % r["serial_cpu_ms"],
                "-" if r["speedup_vs_serial"] != r["speedup_vs_serial"] else "%.2f" % r["speedup_vs_serial"],
                r["rows_per_s_cpu"]))
    lines += ["", "### Real serving path (decode under _DECODE_LOCK)", "",
              "| label | sessions | steps/s | p50 ms | p99 ms | max ms | CPU s | cores | RSS peak MB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary["serving"]:
        lines.append("| %s | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f | %.1f |" % (
            r["label"], r["sessions"], r["steps_per_s"], r["lat_ms_p50"],
            r["lat_ms_p99"], r["lat_ms_max"], r["cpu_s"], r["cores_used"],
            r["rss_peak_mb"]))
    lines += ["", "### f32 vs f16 parity (same process, same rows)", "",
              "| n | max abs logit diff | relative | argmax agree |", "|---:|---:|---:|---:|"]
    for n, kv in sorted(summary["parity"].items(), key=lambda kv: int(kv[0])):
        lines.append("| %s | %s | %s | %s |" % (
            n, kv.get("max_abs_logit_diff"), kv.get("relative"),
            kv.get("argmax_agree")))
    table = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "tables.md"), "w") as fh:
        fh.write(table)
    print(table)


if __name__ == "__main__":
    main()
