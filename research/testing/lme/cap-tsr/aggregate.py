#!/usr/bin/env python3
"""Assemble the measured tables for the CAP/TSR report from the JSON outputs.

Reads pool_summary.json, tsr_base_em.json, tsr_base_judge.json,
tsr_cap_em.json, tsr_cap_judge.json and cap_results.json in this directory and
prints markdown.  Numbers are read, never retyped.
"""
import json
import os

R = os.path.dirname(os.path.abspath(__file__))


def load(name, default=None):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else default


def f(x, d=3):
    return "-" if x is None else ("%.*f" % (d, x))


def pool_table(pool):
    out = []
    for tag in ("base", "cap"):
        p = pool.get(tag)
        if not p:
            continue
        out.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (
            tag, p["n"], f(p["mean_cands"], 1), f(p["any"]), f(p["r@10_em"]),
            f(p["r@25_em"]), f(p["any_judge"]), f(p["r@25_judge"])))
    return "\n".join(out)


def per_type_table(pool):
    lines = ["| type | n | base recall | base r@25 em | cap recall | cap r@25 em | base judge | cap judge |",
             "|---|---|---|---|---|---|---|---|"]
    types = sorted({t for tag in pool for t in (pool[tag].get("per_type") or {})})
    for t in types:
        b = (pool.get("base") or {}).get("per_type", {}).get(t, {})
        c = (pool.get("cap") or {}).get("per_type", {}).get(t, {})
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            t, b.get("n", "-"), f(b.get("any")), f(b.get("r@25_em")),
            f(c.get("any")), f(c.get("r@25_em")), f(b.get("any_judge")),
            f(c.get("any_judge"))))
    return "\n".join(lines)


def tsr_table(runs):
    lines = ["| run | variant | r@1 | r@5 | r@10 | r@25 | MRR | any |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in runs:
        if not r:
            continue
        lines.append("| %s | prior | %s | %s | %s | %s | %s | %s |" % (
            name, f(r["prior"]["r@1"]), f(r["prior"]["r@5"]), f(r["prior"]["r@10"]),
            f(r["prior"]["r@25"]), f(r["prior"]["mrr"]), f(r["prior"]["any"])))
        for m, v in r["loto"].items():
            lines.append("| %s | LOTO %s | %s | %s | %s | %s | %s | %s |" % (
                name, m, f(v["r@1"]), f(v["r@5"]), f(v["r@10"]), f(v["r@25"]),
                f(v["mrr"]), f(v["any"])))
        for m, v in r["heldout"].items():
            lines.append("| %s | heldout %s | %s | %s | %s | %s | %s | %s |" % (
                name, m, f(v["r@1"]), f(v["r@5"]), f(v["r@10"]), f(v["r@25"]),
                f(v["mrr"]), f(v["any"])))
        v = r["shuffled"]
        lines.append("| %s | shuffled labels | %s | %s | %s | %s | %s | %s |" % (
            name, f(v["r@1"]), f(v["r@5"]), f(v["r@10"]), f(v["r@25"]), f(v["mrr"]),
            f(v["any"])))
    return "\n".join(lines)


def tsr_per_type(runs):
    lines = ["| run | type | n | r@10 | r@25 | MRR |", "|---|---|---|---|---|---|"]
    for name, r in runs:
        for t, v in ((r or {}).get("loto", {}).get("all", {}).get("per_type", {}) or {}).items():
            lines.append("| %s | %s | %d | %s | %s | %s |" % (
                name, t, v["n"], f(v["r@10"]), f(v["r@25"]), f(v["mrr"])))
    return "\n".join(lines)


def perm_table(runs, top=8):
    lines = ["| run | feature | r@10 drop |", "|---|---|---|"]
    for name, r in runs:
        perm = (r or {}).get("permutation")
        if not perm:
            continue
        for k, v in sorted(perm["drop"].items(), key=lambda kv: -kv[1])[:top]:
            lines.append("| %s | %s | %+.4f |" % (name, k, v))
        for k, v in sorted(perm["drop"].items(), key=lambda kv: kv[1])[:3]:
            if v < 0:
                lines.append("| %s | %s | %+.4f |" % (name, k, v))
    return "\n".join(lines)


def calib_table(runs):
    lines = ["| run | decile | n | top-1 precision | base rate | ratio |", "|---|---|---|---|---|---|"]
    for name, r in runs:
        for d in (r or {}).get("calibration", [])[-3:]:
            ratio = d["precision"] / d["base_rate"] if d["base_rate"] else 0
            lines.append("| %s | %d | %d | %s | %s | %s |" % (
                name, d["decile"], d["n"], f(d["precision"]), f(d["base_rate"]),
                f(ratio, 2)))
    return "\n".join(lines)


def cap_table(cap):
    if not cap:
        return ""
    lines = ["| type | n | base em | cap em | cap-only em | base judge | cap judge | cap-only judge |",
             "|---|---|---|---|---|---|---|---|"]
    for t, v in cap["per_type"].items():
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (
            t, v["n"], f(v["y_em_base"]), f(v["y_em_cap"]), f(v["y_em_cap_only"]),
            f(v["y_judge_base"]), f(v["y_judge_cap"]), f(v["y_judge_cap_only"])))
    return "\n".join(lines)


def cap_health(cap):
    if not cap:
        return ""
    return "\n".join([
        "program candidates: %d, positive em %d, judge %d"
        % (cap["program_candidates"], cap["program_positive"]["em"],
           cap["program_positive"]["judge"]),
        "recompute ok: %s; mean view agreement: %s"
        % (f(cap["program_recompute_ok"]), f(cap["agreement_mean"], 2)),
        "CAP-only emission ops: %s" % ", ".join(
            "%s %d" % (k, v) for k, v in sorted(cap["cap_only_ops"].items(),
                                                key=lambda kv: -kv[1])[:10]),
        "residual kinds: %s" % ", ".join(
            "%s %d" % (k, v) for k, v in sorted(cap["program_residual_kinds"].items(),
                                                key=lambda kv: -kv[1])[:8]),
    ])


def main():
    pool = load("pool_summary.json", {})
    cap = load("cap_results.json")
    runs = [("base/em", load("tsr_base_em.json")),
            ("base/judge", load("tsr_base_judge.json")),
            ("cap/em", load("tsr_cap_em.json")),
            ("cap/judge", load("tsr_cap_judge.json")),
            ("base/em certshuf", load("tsr_base_em_certshuf.json")),
            ("cap/em certshuf", load("tsr_cap_em_certshuf.json")),
            ("base/em pairwise", load("tsr_base_em_pairwise.json")),
            ("cap/em pairwise", load("tsr_cap_em_pairwise.json"))]
    print("### Pool\n")
    print("| pool | n | mean cands | recall em | r@10 em | r@25 em | recall judge | r@25 judge |")
    print("|---|---|---|---|---|---|---|---|")
    print(pool_table(pool))
    print("\n### Pool per type\n")
    print(per_type_table(pool))
    print("\n### TSR\n")
    print(tsr_table(runs))
    print("\n### TSR per type (LOTO, all features)\n")
    print(tsr_per_type(runs))
    print("\n### Permutation importance (r@10 drop)\n")
    print(perm_table(runs))
    print("\n### Calibration (top score deciles)\n")
    print(calib_table(runs))
    print("\n### CAP per type\n")
    print(cap_table(cap))
    print("\n### CAP certificate health\n")
    print(cap_health(cap))


if __name__ == "__main__":
    main()
