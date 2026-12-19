"""Collect study.py JSONs into one comparison table.

    python training/fusion/study_report.py /data/agent-work/tmp/wi2

Every arm in the directory was run by the same study.py with the same tasks,
steps and eval split; this only aggregates, it never re-runs anything. The
markdown table is the one pasted into the report, so the numbers in the
prose and the numbers in the file cannot drift apart.
"""
import json
import os
import sys

TASKS = ("fact_recall", "structured", "span", "mqar", "command_value",
         "copy", "multihop", "update")
#: value tasks: the answer is a bound value, not a byte-copy or a single-byte
#: association. mqar and copy are reported but excluded from this mean because
#: they are a different regime (and mqar's CE dominates any plain average).
VALUE_TASKS = ("fact_recall", "structured", "span", "command_value",
               "multihop", "update")


def load(path):
    with open(path) as fh:
        return json.load(fh)


def cell(metrics, task, key):
    row = (metrics.get("final") or {}).get(task) or {}
    v = row.get(key)
    return "-" if v is None else ("%.3f" % v if isinstance(v, float) else str(v))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    arms = []
    for name in sorted(os.listdir(d)):
        if not name.endswith(".json"):
            continue
        m = load(os.path.join(d, name))
        if "variant" not in m or "final" not in m:
            continue
        arms.append(m)
    arms.sort(key=lambda m: m.get("params", 0))
    if not arms:
        print("no study JSONs in", d)
        return 1
    head = ["variant", "params", "s/step"]
    for t in TASKS:
        head += [t[:6] + ".em", t[:6] + ".ce", t[:6] + ".tok"]
    head += ["mean.ce", "mean.tok", "val.ce", "val.tok", "shuf.em", "drop.em",
             "lat1", "lat4", "det", "iso", "mem.argmax"]
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join(["---"] * len(head)) + "|")
    for m in arms:
        row = [m["variant"], str(m.get("params")), "%.3f" % m.get("sec_per_step", 0)]
        ces, toks = [], []
        for t in TASKS:
            for k in ("em", "ce", "tok"):
                row.append(cell(m, t, k))
            r = (m.get("final") or {}).get(t) or {}
            if isinstance(r.get("ce"), (int, float)):
                ces.append(r["ce"])
            if isinstance(r.get("tok"), (int, float)):
                toks.append(r["tok"])
        row.append("%.3f" % (sum(ces) / len(ces)) if ces else "-")
        row.append("%.3f" % (sum(toks) / len(toks)) if toks else "-")
        vces = [((m.get("final") or {}).get(t) or {}).get("ce")
                for t in VALUE_TASKS]
        vtok = [((m.get("final") or {}).get(t) or {}).get("tok")
                for t in VALUE_TASKS]
        vces = [v for v in vces if isinstance(v, (int, float))]
        vtok = [v for v in vtok if isinstance(v, (int, float))]
        row.append("%.3f" % (sum(vces) / len(vces)) if vces else "-")
        row.append("%.3f" % (sum(vtok) / len(vtok)) if vtok else "-")
        for c in ("shuffle", "drop"):
            ctl = m.get("control_" + c) or {}
            ems = [v.get("em") for v in ctl.values() if isinstance(v, dict)]
            ems = [e for e in ems if isinstance(e, (int, float))]
            row.append("%.3f" % (sum(ems) / len(ems)) if ems else "-")
        lat = m.get("latency") or {}
        row.append("%.2f" % lat.get("batch1_ms_per_token", 0))
        row.append("%.2f" % lat.get("batch4_ms_per_token", 0))
        saf = m.get("safety") or {}
        row.append("%.1e" % saf.get("determinism_maxdiff", 0))
        row.append("%.1e" % saf.get("batch_isolation_maxdiff", 0))
        row.append("%.2f" % (saf.get("memory_sensitivity_argmax") or 0))
        print("| " + " | ".join(row) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
