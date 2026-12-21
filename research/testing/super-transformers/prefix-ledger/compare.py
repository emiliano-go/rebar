#!/usr/bin/env python3
"""Compare a PrefixLedger run with the baseline on the same 800 rows.

    python compare.py baseline-mt.json ledger-mt-full.json

Prints per-category pass/turn-exact numbers, the episodes that flipped, and
the error-type transitions of the flipped set.  Writes nothing unless
``PL_COMPARE_OUT`` names a JSON path.
"""
import ast
import json
import os
import sys


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _call_key(text):
    """(name, sorted values) so keyword and positional calls compare equal."""
    try:
        node = ast.parse(str(text), mode="eval").body
    except SyntaxError:
        return (str(text), ())
    if not isinstance(node, ast.Call):
        return (str(text), ())
    name = getattr(node.func, "id", None) or ast.unparse(node.func)
    values = []
    for kw in node.keywords:
        try:
            values.append(repr(ast.literal_eval(kw.value)))
        except ValueError:
            values.append(ast.unparse(kw.value))
    for arg in node.args:
        try:
            values.append(repr(ast.literal_eval(arg)))
        except ValueError:
            values.append(ast.unparse(arg))
    return (name, tuple(sorted(values)))


def semantic_turn(mark):
    """Turn exactness by parsed call values, not by rendered string."""
    got = sorted(_call_key(c) for step in (mark.get("steps") or [])
                 for c in step)
    want = sorted(_call_key(c) for c in (mark.get("want") or []))
    return got == want


def prefix_curve(rows, kmax=5, exact=None):
    """Joint prefix exactness: every turn 0..k exact, not just turn k."""
    exact = exact or (lambda mark: bool(mark.get("exact")))
    curve = []
    for k in range(kmax + 1):
        ok = seen = 0
        for row in rows:
            marks = row.get("turn_marks") or []
            if len(marks) <= k:
                continue
            seen += 1
            if all(exact(m) for m in marks[:k + 1]):
                ok += 1
        curve.append({"k": k, "exact": ok, "episodes": seen,
                      "rate": (ok / seen) if seen else 0.0})
    return curve


def counts(cat):
    return {
        "pass": cat["correct_count"],
        "total": cat["total_count"],
        "turn_exact": cat.get("turn_exact", 0),
        "turn_total": cat.get("turn_total", 0),
        "turn_multiset": cat.get("turn_multiset", 0),
    }


def main():
    base = load(sys.argv[1])
    var = load(sys.argv[2])
    out = {"baseline": sys.argv[1], "variant": sys.argv[2],
           "mode": var.get("mode"), "categories": {}, "flips": {},
           "prefix": {}}
    print("| category | baseline | ledger | delta | turn exact base -> ledger |")
    print("|---|---|---|---|---|")
    total_pass = total_all = 0
    for category in base["categories"]:
        b = counts(base["categories"][category])
        v = counts(var["categories"][category])
        total_pass += v["pass"]
        total_all += v["total"]
        out["categories"][category] = {"baseline": b, "ledger": v}
        print("| %s | %d/%d (%.2f%%) | %d/%d (%.2f%%) | %+d | %d -> %d |"
              % (category, b["pass"], b["total"],
                 100.0 * b["pass"] / b["total"], v["pass"], v["total"],
                 100.0 * v["pass"] / v["total"], v["pass"] - b["pass"],
                 b["turn_exact"], v["turn_exact"]))
    print("| **all** | **%d/%d (%.2f%%)** | **%d/%d (%.2f%%)** | **%+d** | "
          "**%d -> %d** |"
          % (sum(c["baseline"]["pass"] for c in out["categories"].values()),
             sum(c["baseline"]["total"] for c in out["categories"].values()),
             100.0 * sum(c["baseline"]["pass"]
                         for c in out["categories"].values())
             / sum(c["baseline"]["total"]
                   for c in out["categories"].values()),
             total_pass, total_all, 100.0 * total_pass / total_all,
             total_pass - sum(c["baseline"]["pass"]
                              for c in out["categories"].values()),
             sum(c["baseline"]["turn_exact"]
                 for c in out["categories"].values()),
             sum(c["ledger"]["turn_exact"]
                 for c in out["categories"].values())))

    print("\njoint prefix exactness (all turns 0..k exact, rendered string)")
    print("| category | arm | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 |")
    print("|---|---|---|---|---|---|---|---|")
    for category in base["rows"]:
        arm_curves = {}
        for arm, doc in (("baseline", base), ("ledger", var)):
            curve = prefix_curve(doc["rows"][category])
            arm_curves[arm] = curve
            cells = " | ".join("%d/%d" % (c["exact"], c["episodes"])
                               for c in curve)
            print("| %s | %s | %s |" % (category, arm, cells))
        out["prefix"][category] = arm_curves

    print("\njoint prefix exactness (all turns 0..k exact, parsed values)")
    print("| category | arm | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 |")
    print("|---|---|---|---|---|---|---|---|")
    sem = {}
    for category in base["rows"]:
        arm_curves = {}
        for arm, doc in (("baseline", base), ("ledger", var)):
            curve = prefix_curve(doc["rows"][category], exact=semantic_turn)
            arm_curves[arm] = curve
            cells = " | ".join("%d/%d" % (c["exact"], c["episodes"])
                               for c in curve)
            print("| %s | %s | %s |" % (category, arm, cells))
        sem[category] = arm_curves
    out["prefix_semantic"] = sem

    for category in base["rows"]:
        base_rows = {r["id"]: r for r in base["rows"][category]}
        var_rows = {r["id"]: r for r in var["rows"][category]}
        gained, lost, changed = [], [], []
        for rid, b in base_rows.items():
            v = var_rows.get(rid) or {}
            if v.get("valid") and not b.get("valid"):
                gained.append({"id": rid, "from": b.get("error_type"),
                               "to": "valid"})
            elif b.get("valid") and not v.get("valid"):
                lost.append({"id": rid, "from": "valid",
                             "to": v.get("error_type")})
            elif (not b.get("valid")) and (not v.get("valid")) and \
                    b.get("error_type") != v.get("error_type"):
                changed.append({"id": rid, "from": b.get("error_type"),
                                "to": v.get("error_type")})
        out["flips"][category] = {"gained": gained, "lost": lost,
                                  "changed": changed}
        print("\n%s: gained %d, lost %d, error-type changed %d"
              % (category, len(gained), len(lost), len(changed)))
        for row in gained:
            print("  + %s  (%s -> valid)" % (row["id"], row["from"]))
        for row in lost:
            print("  - %s  (valid -> %s)" % (row["id"], row["to"]))

    out["stats"] = var.get("stats", {})
    if out["stats"]:
        print("\nledger activity (sum over categories):")
        keys = sorted({k for s in out["stats"].values() for k in s})
        for key in keys:
            print("  %-16s %s" % (key, sum(s.get(key, 0)
                                          for s in out["stats"].values())))
    dest = os.environ.get("PL_COMPARE_OUT")
    if dest:
        with open(dest, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print("\nwrote", dest)


if __name__ == "__main__":
    main()
