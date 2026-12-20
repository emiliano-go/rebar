#!/usr/bin/env python3
"""Summarize qualbench TSV into the finding-10 report metrics.

Input: the TSV qualbench prints (CFG / PROMPT / RUN / EV / ROWMARGIN / ROWCOST).
Output: metrics.json plus a markdown table block on stdout.
"""
import json
import sys
from collections import defaultdict

BIN = 0.05


def parse(path):
    runs = []
    evs = []
    rowmargin = defaultdict(int)
    rowcost = []
    cfg = None
    prompts = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if not f or not f[0]:
            continue
        if f[0] == "CFG":
            cfg = dict(x.split("=", 1) for x in f[1:])
        elif f[0] == "PROMPT":
            prompts[f[1]] = int(f[2])
        elif f[0] == "RUN":
            runs.append(
                {
                    "prompt": f[1],
                    "label": f[2],
                    "k": int(f[3]),
                    "gen": int(f[4]),
                    "sweeps": int(f[5]),
                    "rows": int(f[6]),
                    "accepted": int(f[7]),
                    "committed": int(f[8]),
                    "triggers": int(f[9]),
                    "branch_accepts": int(f[10]),
                    "mismatches": int(f[11]),
                    "parity": int(f[12]),
                    "wall": float(f[13]),
                }
            )
        elif f[0] == "EV":
            evs.append(
                {
                    "prompt": f[1],
                    "label": f[2],
                    "pos": int(f[3]),
                    "draft_len": int(f[4]),
                    "a": int(f[5]),
                    "margin": float(f[6]),
                    "p1": float(f[7]),
                    "p2": float(f[8]),
                    "alt": int(f[9]),
                    "next": None if f[10] == "-" else int(f[10]),
                    "branch": int(f[11]),
                }
            )
        elif f[0] == "ROWMARGIN":
            rowmargin[int(f[2])] += int(f[3])
        elif f[0] == "ROWCOST":
            rowcost.append({"n": int(f[1]), "us": float(f[2])})
    return cfg, prompts, runs, evs, rowmargin, rowcost


def agg(runs):
    s = defaultdict(int)
    wall = 0.0
    for r in runs:
        for k in (
            "sweeps",
            "rows",
            "accepted",
            "committed",
            "triggers",
            "branch_accepts",
            "mismatches",
        ):
            s[k] += r[k]
        s["parity"] += r["parity"]
        wall += r["wall"]
    out = dict(s)
    out["n"] = len(runs)
    out["wall"] = wall
    out["accepted_per_sweep"] = s["accepted"] / s["sweeps"] if s["sweeps"] else 0
    out["committed_per_sweep"] = s["committed"] / s["sweeps"] if s["sweeps"] else 0
    out["accepted_per_row"] = s["accepted"] / s["rows"] if s["rows"] else 0
    out["rows_per_sweep"] = s["rows"] / s["sweeps"] if s["sweeps"] else 0
    out["trigger_rate"] = s["triggers"] / s["mismatches"] if s["mismatches"] else 0
    out["branch_accept_rate"] = (
        s["branch_accepts"] / s["triggers"] if s["triggers"] else 0
    )
    return out


def main(path):
    cfg, prompts, runs, evs, rowmargin, rowcost = parse(path)
    by_label = defaultdict(list)
    for r in runs:
        by_label[r["label"]].append(r)
    summary = {lab: agg(rs) for lab, rs in by_label.items()}

    base_evs = [e for e in evs if e["label"] == "reject"]
    hist = defaultdict(int)
    for e in base_evs:
        hist[int(e["margin"] / BIN)] += 1
    total = sum(hist.values())
    hist_rows = [
        {
            "lo": round(i * BIN, 2),
            "hi": round(min((i + 1) * BIN, 1.0), 2),
            "count": hist.get(i, 0),
            "share": hist.get(i, 0) / total if total else 0,
        }
        for i in range(21)
    ]

    cal = defaultdict(lambda: {"n": 0, "branch": 0, "p1": 0.0, "p2": 0.0})
    for e in base_evs:
        b = int(e["margin"] / BIN)
        c = cal[b]
        c["n"] += 1
        c["branch"] += e["branch"]
        c["p1"] += e["p1"]
        c["p2"] += e["p2"]
    cal_rows = [
        {
            "lo": round(i * BIN, 2),
            "hi": round((i + 1) * BIN, 2),
            **v,
            "branch_rate": v["branch"] / v["n"] if v["n"] else 0,
            "mean_p1": v["p1"] / v["n"] if v["n"] else 0,
            "mean_p2": v["p2"] / v["n"] if v["n"] else 0,
        }
        for i, v in sorted(cal.items())
    ]

    base = summary.get("reject")
    out = {
        "cfg": cfg,
        "prompt_bytes": prompts,
        "summary": summary,
        "margin_histogram": hist_rows,
        "margin_calibration": cal_rows,
        "row_margin_histogram": {str(i): rowmargin.get(i, 0) for i in range(20)},
        "row_cost_us": rowcost,
    }
    with open(sys.argv[2] if len(sys.argv) > 2 else "metrics.json", "w") as f:
        json.dump(out, f, indent=1)

    print("\n## aggregate by variant\n")
    print(
        "| variant | sweeps | rows/sweep | accepted/sweep | committed/sweep | accepted/row | triggers | branch acc | parity | wall s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lab, s in summary.items():
        print(
            f"| {lab} | {s['sweeps']} | {s['rows_per_sweep']:.3f} | {s['accepted_per_sweep']:.3f} | "
            f"{s['committed_per_sweep']:.3f} | {s['accepted_per_row']:.3f} | {s['triggers']} | "
            f"{s['branch_accept_rate']:.3f} | {s['parity']}/{s['n']} | {s['wall']:.2f} |"
        )
    if base:
        print("\n## accepted/sweep relative to reject\n")
        for lab, s in summary.items():
            print(f"- {lab}: {s['accepted_per_sweep'] / base['accepted_per_sweep']:.3f}x")

    print("\n## per prompt: accepted/sweep (sweeps, triggers, branch accepts)\n")
    labels = list(dict.fromkeys(r["label"] for r in runs))
    print("| prompt | " + " | ".join(labels) + " |")
    print("|---" * (len(labels) + 1) + "|")
    for prompt in dict.fromkeys(r["prompt"] for r in runs):
        cells = []
        for lab in labels:
            rs = [r for r in runs if r["prompt"] == prompt and r["label"] == lab]
            s = agg(rs)
            cells.append(
                f"{s['accepted_per_sweep']:.2f} ({s['sweeps']}, {s['triggers']}, {s['branch_accepts']})"
            )
        print(f"| {prompt} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qualbench.tsv")
