"""Aggregate the CopySpec result JSONs into a markdown table.

    .venv/bin/python research/testing/super-transformers/copyspec/summarize.py \
        research/testing/super-transformers/copyspec/results-k*.json
"""
import glob
import json
import sys


def main(paths):
    if not paths:
        paths = sorted(glob.glob("research/testing/super-transformers/copyspec/results-k*.json"))
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as handle:
            s = json.load(handle)["summary"]
        rows.append(s)
    rows.sort(key=lambda s: s["k"])
    head = ("| k | rows | parity | drafted | accepted | acceptance | mean emitted/round "
            "| V-ratio proxy | CPU speedup | bytes/s base -> spec |")
    print(head)
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in rows:
        widths = s["verified_histogram_mean"] if "verified_histogram_mean" in s else None
        print("| %d | %d | %d/%d | %d | %d | %.3f | %.3f | %s | %.2fx | %.1f -> %.1f |" % (
            s["k"], s["rows"], s["parity_rows"], s["rows"], s["drafted"], s["accepted"],
            s["acceptance"] or 0, s["mean_emitted_per_round"] or 0,
            "-" if widths is None else "%.2f" % widths,
            s["cpu_speedup"] or 0,
            s["baseline_bytes_per_cpu_s"] or 0, s["spec_bytes_per_cpu_s"] or 0))
    print()
    print("per-position acceptance (position 1..k-1):")
    for s in rows:
        print("  k=%d  %s  reached %s" % (s["k"], s["per_position_acceptance"],
                                          s["positions_reached"]))
    print()
    print("by matched order (drafted/accepted):")
    for s in rows:
        print("  k=%d  %s" % (s["k"], s["by_order"]))


if __name__ == "__main__":
    main(sys.argv[1:])
