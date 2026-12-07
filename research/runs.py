#!/usr/bin/env python3
"""Run ledger: one row per (log file, run).

A run starts at a `stage: init` row. A file can hold more than one run, and it
does whenever a queue script was pointed at the same --log path twice; the logs
are opened append-mode, so the second run appends a fresh `init` and restarts
its step numbering at 100. Splitting on `init` keeps the two visible instead of
letting a later run's numbers silently overwrite an earlier one's meaning.

    python rebar/runs.py                       # every arm, newest first
    python rebar/runs.py --filter think        # substring on the file name
    python rebar/runs.py --running             # only arms with no final row
"""
import argparse
import glob
import json
import os
import time

RUNS = "/data/ornith-byte/runs"

# Printed in this order when a run's config carries them.
CFG_ORDER = [
    "passes", "proxmode", "opt", "scratch", "cot", "pad", "tool",
    "kmax", "nedges", "tail", "dmax", "window",
    "steps", "batch", "seq", "lr", "emb_std", "minutes",
]

# A run's headline number: the first of these that its final/eval row carries.
SCORE = ["mean", "val_ce", "ce", "best"]


def parse(path):
    """All runs in one log file, in the order they started."""
    out = []
    cur = None
    for line in open(path, errors="replace"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        stage = row.get("stage")
        if stage == "init":
            if cur is not None:
                out.append(cur)
            cur = {
                "cfg": {k: v for k, v in row.items() if k != "stage"},
                "rows": 0,
                "last_step": 0,
                "evals": 0,
                "final": None,
                "last_eval": None,
                "elapsed": None,
            }
        if cur is None:
            continue
        cur["rows"] += 1
        if "elapsed_s" in row:
            cur["elapsed"] = row["elapsed_s"]
        if stage == "train":
            cur["last_step"] = max(cur["last_step"], row.get("step") or 0)
        elif stage == "eval":
            cur["evals"] += 1
            cur["last_eval"] = row
            cur["last_step"] = max(cur["last_step"], row.get("step") or 0)
        elif stage == "final":
            cur["final"] = row
    if cur is not None:
        out.append(cur)
    return out


def score(row):
    if not row:
        return None
    for key in SCORE:
        if isinstance(row.get(key), (int, float)):
            return key, row[key]
    return None


def cfg_str(cfg):
    parts = []
    for key in CFG_ORDER:
        if key in cfg:
            val = cfg[key]
            if val is False or val == 0 or val == "":
                continue
            parts.append("%s=%s" % (key, val))
    known = set(CFG_ORDER) | {"params"}
    extra = sorted(k for k in cfg if k not in known)
    parts.extend("%s=%s" % (k, cfg[k]) for k in extra)
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=RUNS)
    ap.add_argument("--filter", default="")
    ap.add_argument("--running", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--age", type=float, default=180.0,
                    help="seconds since last write before a run counts as stopped")
    args = ap.parse_args()

    rows = []
    for path in glob.glob(os.path.join(args.dir, "*.jsonl")):
        name = os.path.basename(path)[:-6]
        if args.filter and args.filter not in name:
            continue
        age = time.time() - os.path.getmtime(path)
        found = parse(path)
        for index, run in enumerate(found, 1):
            done = run["final"] is not None
            if not done and age > args.age:
                status = "stopped"
            elif not done:
                status = "running"
            else:
                status = "done"
            if args.running and done:
                continue
            rows.append((os.path.getmtime(path), name, index, len(found),
                         status, run))

    rows.sort(key=lambda r: -r[0])
    if args.limit:
        rows = rows[: args.limit]

    print("| arm | run | status | step | score | s | config |")
    print("|---|---|---|---|---|---|---|")
    for _, name, index, count, status, run in rows:
        tag = name + ("#%d" % index if count > 1 else "")
        sc = score(run["final"]) or score(run["last_eval"])
        text = "%.4f %s" % (sc[1], sc[0]) if sc else "-"
        elapsed = "%.0f" % run["elapsed"] if run["elapsed"] is not None else "-"
        print("| %s | %d/%d | %s | %d | %s | %s | %s |" % (
            tag, index, count, status, run["last_step"], text, elapsed,
            cfg_str(run["cfg"])))

    multi = sum(1 for r in rows if r[3] > 1)
    live = sum(1 for r in rows if r[4] == "running")
    print()
    print("%d runs in %d files; %d running, %d files hold more than one run."
          % (len(rows), len({r[1] for r in rows}), live, multi))


if __name__ == "__main__":
    main()
