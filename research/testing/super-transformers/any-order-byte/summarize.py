"""Aggregate anyorder_train.py run JSONs into one markdown table + results.json.

Usage: python summarize.py <runs-dir> [<runs-dir> ...]
Reads every *.json in the given directories (skipping the aggregate file) and
writes anyorder_summary.md and anyorder_results.json next to this script.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("arm", "seed", "steps", "length", "batch", "lr", "mix", "finetune_start")


def load(dirs):
    runs = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(path) as fh:
                rec = json.load(fh)
            if "final" not in rec:
                continue
            rec["_path"] = os.path.relpath(path, HERE)
            rec["run"] = os.path.basename(path)[:-5]
            runs.append(rec)
    return runs


def row(r):
    fin = r.get("final") or {}
    ini = r.get("initial") or {}
    return ("| %s | %d | %d | %.4f | %.4f | %+.2f%% | %.2f | %.1f | %s |"
            % (r["run"], r["seed"], r["steps"], ini.get("bpb", float("nan")),
               fin.get("bpb", float("nan")),
               100.0 * (fin.get("bpb", 0) / ini.get("bpb", 1) - 1) if ini.get("bpb") else float("nan"),
               fin.get("ppl", float("nan")),
               r.get("inference_bytes_per_second", float("nan")),
               r.get("train_seconds", float("nan"))))


def main():
    dirs = sys.argv[1:]
    runs = load(dirs)
    lines = ["| run | seed | steps | initial BPB | final BPB | delta | final PPL | infer B/s | train s |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [row(r) for r in runs]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "anyorder_summary.md"), "w") as fh:
        fh.write(md)
    with open(os.path.join(HERE, "anyorder_results.json"), "w") as fh:
        json.dump([{k: r.get(k) for k in KEYS + ("run", "initial", "final",
                  "inference_bytes_per_second", "inference_forward_seconds_b8_l128",
                  "train_seconds", "params", "val_windows", "_path")}
                   for r in runs], fh, indent=1)
    print(md)


if __name__ == "__main__":
    main()
