#!/usr/bin/env python3
"""Summarise rope_budget.json into the markdown tables used by REPORT.md."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def main(path):
    d = json.load(open(path))
    out = []
    w = out.append
    b = d["baseline"]
    w("| corpus | CE | PPL | bytes |")
    w("|---|---:|---:|---:|")
    w("| intent val rows | %.6f | %.4f | %d rows |" % (b["ce_intent"], b["ppl_intent"], d["meta"]["intent_rows"]))
    w("| intent val, 512-byte chunks | %.6f | %.4f | %s |" % (
        b["ce_intent_long"], b["ppl_intent_long"],
        ", ".join(str(n) for _, n in d["meta"]["intent_long"])))
    w("| repo docs (OOD reference) | %.6f | %.1f | %s |" % (
        b["ce_docs_ood"], b["ppl_docs_ood"],
        sum(n for _, n in d["meta"]["docs"])))

    w("\n### E2 per-layer phase-off\n")
    w("| layer | dCE intent | dCE long | rank |")
    w("|---|---:|---:|---:|")
    lo = d["layer_off"]
    order = d["demand"]["rank_phase_off"]
    for li, key in enumerate("L%d" % i for i in range(len(lo))):
        r = lo[key]
        w("| %s | %+.6f | %+.6f | %d |" % (key, r["d_ce_intent"], r["d_ce_intent_long"],
                                          order.index(li) + 1))

    w("\n### E3 per-pair demand (dCE intent)\n")
    w("| layer | " + " | ".join("p%d" % p for p in range(d["meta"]["pairs_per_layer"])) + " |")
    w("|---|" + "---:|" * d["meta"]["pairs_per_layer"])
    for li in range(d["meta"]["layers"]):
        row = d["pair_off"]["L%d" % li]
        w("| L%d | " % li + " | ".join("%+.5f" % v for v in row) + " |")
    w("\n| layer | sum pairs 0-7 | sum pairs 8-15 | pair-sum demand |")
    w("|---|---:|---:|---:|")
    P = d["meta"]["pairs_per_layer"]
    for li in range(d["meta"]["layers"]):
        row = d["pair_off"]["L%d" % li]
        w("| L%d | %+.5f | %+.5f | %+.5f |" % (
            li, sum(row[:P // 2]), sum(row[P // 2:]), sum(row)))

    w("\n### E4 fixed-budget allocation\n")
    w("| budget | variant | coverage | CE intent | dCE intent | CE long | dCE long |")
    w("|---:|---|---:|---:|---:|---:|---:|")
    for B, variants in sorted(d["alloc"].items(), key=lambda kv: -int(kv[0][1:])):
        for name, r in variants.items():
            w("| %s | %s | %s | %.6f | %+.6f | %.6f | %+.6f |" % (
                B, name, "/".join(map(str, r["coverage"])), r["ce_intent"],
                r["d_ce_intent"], r["ce_intent_long"], r["d_ce_intent_long"]))

    w("\n### E5 length extrapolation (CE over last 32 bytes)\n")
    names = list(d["length"])
    lengths = list(d["length"][names[0]])
    w("| variant | " + " | ".join(lengths) + " |")
    w("|---|" + "---:|" * len(lengths))
    for name in names:
        w("| %s | " % name + " | ".join("%.3f" % d["length"][name][L] for L in lengths) + " |")

    w("\n### E6 speed (1 thread, interleaved reps)\n")
    w("| T | variant | median ms | min ms | bytes/s |")
    w("|---|---|---:|---:|---:|")
    for T in ("T128", "T512"):
        for name, r in d["speed"][T].items():
            w("| %s | %s | %.2f | %.2f | %.1f |" % (
                T, name, r["median_s"] * 1e3, r["min_s"] * 1e3, r["bytes_per_s_median"]))

    w("\n### E7 coverage upgrade (uniform 8 -> 16 on one layer)\n")
    up = d["upgrade"]
    w("uniform-8 baseline CE: %.6f (dCE vs full RoPE %+.6f)" % (
        up["base_ce_intent_uniform8"], up["base_d_ce_intent_uniform8"]))
    w("\n| layer | benefit | phase-off rank |")
    w("|---|---:|---:|")
    phase = [lo["L%d" % i]["d_ce_intent"] for i in range(len(lo))]
    for li in range(len(phase)):
        w("| L%d | %+.6f | %d |" % (li, up["benefit_by_layer"][li],
                                   sorted(range(len(phase)), key=lambda i: -phase[i]).index(li) + 1))
    w("\nSpearman(phase-off, upgrade benefit) = %.3f" % spearman(phase, up["benefit_by_layer"]))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "rope_budget.json"))
