#!/usr/bin/env python3
"""Render the saved reranker JSONs as the markdown tables used in README.md."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["stage1", "raw_pair", "cross_pair", "cross_raw_pair",
         "cross_raw_hard", "cross_raw_shuf", "cross_raw_certshuf",
         "label_free"]


def load():
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "rr_*.json"))):
        d = json.load(open(p))
        out[os.path.basename(p)[:-5]] = d
    return out


def fmt(r):
    return "%.3f / %.3f / %.3f" % (r["r@1"], r["r@10"], r["r@25"])


def main():
    runs = load()
    print("# Tables\n")
    print("Every cell is r@1 / r@10 / r@25 over the full 500-case pool. The")
    print("shortlist ceiling is the fraction of cases with a positive in the")
    print("top-K shortlist, so r@K can never exceed it.\n")

    print("## 1. LOTO main grid\n")
    print("| run | K | ceiling | " + " | ".join(ORDER) + " |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, d in runs.items():
        for K in d["Ks"]:
            blk = d["K%d" % K]
            cells = []
            for v in ORDER:
                if v == "stage1":
                    r = blk["stage1"]
                elif v in blk["variants"]:
                    r = blk["variants"][v]
                else:
                    cells.append("-")
                    continue
                cells.append(fmt(r))
            print("| %s | %d | %.3f | %s |"
                  % (name, K, blk["ceiling"]["any"], " | ".join(cells)))
    print()

    print("## 2. Heldout split (case-level md5 parity, both directions)\n")
    print("| run | K | variant | r@1 / r@10 / r@25 |")
    print("|---|---|---|---|")
    for name, d in runs.items():
        for key in d:
            if not key.startswith("heldout_K"):
                continue
            K = key.split("_K")[1]
            for v, r in d[key].items():
                print("| %s | %s | %s | %s |" % (name, K, v, fmt(r)))
    print()

    print("## 3. Top-1 calibration by score decile (K = heldout K)\n")
    print("| run | variant | decile | n | precision | base rate |")
    print("|---|---|---|---|---|---|")
    for name, d in runs.items():
        for K in d["Ks"]:
            for v, r in d["K%d" % K]["variants"].items():
                if "calibration" not in r:
                    continue
                for b in r["calibration"]:
                    print("| %s | %s | %d | %d | %.3f | %.3f |"
                          % (name, v, b["decile"], b["n"], b["precision"],
                             b["base_rate"]))
    print()

    print("## 4. Per type (LOTO, cross_raw_pair)\n")
    print("| run | K | type | n | r@1 / r@10 / r@25 |")
    print("|---|---|---|---|---|")
    for name, d in runs.items():
        for K in d["Ks"]:
            for t, r in d["K%d" % K]["variants"]["cross_raw_pair"][
                    "per_type"].items():
                print("| %s | %d | %s | %d | %s |"
                      % (name, K, t, r["n"], fmt(r)))


if __name__ == "__main__":
    main()
