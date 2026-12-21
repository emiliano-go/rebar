#!/usr/bin/env python3
"""CAP contribution analysis over the saved pool rows.  CPU-only.

Reads rows_base.jsonl.gz and rows_cap.jsonl.gz (written by poolgen.py).  Every
positive candidate is saved, so per-case pool recall and the CAP-only delta are
exact even though negatives are sampled.  View/op positive counts are exact for
positives; rates over negatives would be biased and are not reported.

Usage:
  TMPDIR=/data/agent-work/tmp python3 cap_analysis.py --out cap_results.json
"""
import argparse
import gzip
import json
import os
from collections import Counter, defaultdict

RESULTS = os.path.dirname(os.path.abspath(__file__))


def load(tag):
    rows = []
    path = os.path.join(RESULTS, "rows_%s.jsonl.gz" % tag)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = load("base")
    cap = load("cap")

    def by_qid(rows):
        d = defaultdict(list)
        for r in rows:
            d[r["qid"]].append(r)
        return d

    B, C = by_qid(base), by_qid(cap)
    qids = sorted(set(B) | set(C))
    types = {r["qid"]: r["type"] for r in base}
    out = {"n_cases": len(qids), "saved_rows": {"base": len(base), "cap": len(cap)}}

    def hit(rows, key):
        return any(r[key] for r in rows)

    per_type = defaultdict(Counter)
    cap_only_ops = Counter()
    cap_only_types = Counter()
    for q in qids:
        t = types.get(q, "?")
        b, c = B.get(q, []), C.get(q, [])
        pt = per_type[t]
        pt["n"] += 1
        for key in ("y_em", "y_judge"):
            bh, ch = hit(b, key), hit(c, key)
            pt[key + "_base"] += bh
            pt[key + "_cap"] += ch
            pt[key + "_cap_only"] += (ch and not bh)
            pt[key + "_base_only"] += (bh and not ch)
            if key == "y_em" and ch and not bh:
                cap_only_types[t] += 1
                for r in c:
                    if r["y_em"]:
                        cap_only_ops[r["op"]] += 1
    out["per_type"] = {}
    for t, c in per_type.items():
        n = c["n"]
        out["per_type"][t] = {k: (v if k == "n" else v / n) for k, v in c.items()}
        out["per_type"][t]["n"] = n
    out["cap_only_ops"] = dict(cap_only_ops)
    out["cap_only_types"] = dict(cap_only_types)

    # positive candidates by view and op (exact: all positives are saved)
    def pos_stats(rows):
        views = defaultdict(Counter)
        ops = defaultdict(Counter)
        for r in rows:
            views[r["view"]]["n"] += 1
            views[r["view"]]["em"] += r["y_em"]
            views[r["view"]]["judge"] += r["y_judge"]
            ops[r["op"]]["n"] += 1
            ops[r["op"]]["em"] += r["y_em"]
            ops[r["op"]]["judge"] += r["y_judge"]
        return ({k: dict(v) for k, v in views.items()},
                {k: dict(v) for k, v in ops.items() if v["n"] >= 3})
    out["views_cap"], out["ops_cap"] = pos_stats(cap)

    # certificate health over program candidates
    prog = [r for r in cap if r["view"] == "program"]
    out["program_candidates"] = len(prog)
    out["program_positive"] = {"em": sum(r["y_em"] for r in prog),
                               "judge": sum(r["y_judge"] for r in prog)}
    out["program_recompute_ok"] = (sum(r["cert"]["recompute"] for r in prog) / len(prog)
                                   if prog else None)
    res_kinds = Counter()
    for r in prog:
        for k in r["cert"]["residual_kinds"]:
            res_kinds[k] += 1
    out["program_residual_kinds"] = dict(res_kinds)
    out["program_unit"] = dict(Counter(r["cert"].get("unit") for r in prog))
    allc = cap
    out["recompute_rate_all"] = sum(r["cert"]["recompute"] for r in allc) / len(allc)
    out["agreement_mean"] = sum(r["cert"]["agreement"] for r in allc) / len(allc)

    text = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
