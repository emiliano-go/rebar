"""Assemble the follow-up tables from results/eval_<label>.json.

    TMPDIR=/data/agent-work/tmp <repo>/.venv/bin/python summarize.py 1k 4k ss4k

Prints markdown tables; the README quotes them.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def load(label):
    return json.load(open(os.path.join(RESULTS, f"eval_{label}.json")))


def main(labels):
    runs = {lab: load(lab) for lab in labels}

    print("\n## Quality (acc / bytes per s / speedup), same 1,024 bytes\n")
    schemes = list(next(iter(runs.values()))["quality"])
    print("| Scheme | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for sc in schemes:
        cells = []
        for lab in labels:
            q = runs[lab]["quality"].get(sc)
            cells.append("-" if not q else
                         f"{100 * q['acc']:.2f}% / {q['bytes_per_s']:.1f} / {q['speedup_vs_ar_greedy']:.2f}x")
        print(f"| {sc} | " + " | ".join(cells) + " |")

    print("\n## Grammar battery (20 templates)\n")
    keys = ["raw_valid_rate", "raw_out_valid_rate", "fsm1_valid_rate",
            "fsm2_valid_rate", "fsm2_constrained_mean", "fsm1_replaced_mean",
            "fsm2_replaced_mean", "repair_valid_rate", "repairs_mean",
            "raw_ms_mean", "fsm1_ms_mean", "fsm2_ms_mean"]
    print("| Metric | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for k in keys:
        cells = []
        for lab in labels:
            g = runs[lab].get("grammar", {}).get("summary", {})
            v = g.get(k)
            cells.append("-" if v is None else
                         (f"{v:.3f}" if isinstance(v, float) else str(v)))
        print(f"| {k} | " + " | ".join(cells) + " |")

    print("\n## Exposure bias\n")
    keys = ["head_tf_acc", "head_free_acc", "ar_tf_true_prefix_acc",
            "ar_tf_block_prefix_acc"]
    print("| Metric | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for k in keys:
        cells = []
        for lab in labels:
            e = runs[lab].get("exposure", {})
            cells.append(f"{100 * e[k]:.2f}%" if k in e else "-")
        print(f"| {k} | " + " | ".join(cells) + " |")

    print("\n## Parity\n")
    keys = sorted({k for lab in labels for k in runs[lab].get("parity", {})})
    print("| Check | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for k in keys:
        cells = []
        for lab in labels:
            v = runs[lab].get("parity", {}).get(k)
            cells.append("-" if v is None else
                         (f"{v:.3g}" if isinstance(v, float) else str(v)))
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["1k", "4k", "ss4k"])
