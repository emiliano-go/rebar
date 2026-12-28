"""Scores one or more result files. Answer-in-top-5: any gold regex in the top-5 texts."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def hit(rec):
    gold = rec["gold"]
    if gold == ["ABSTAIN"]:
        return None
    blob = "\n".join(rec["texts"])
    return any(re.search(g, blob, re.I) for g in gold)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    ans = [r for r in rows if r["gold"] != ["ABSTAIN"]]
    unans = [r for r in rows if r["gold"] == ["ABSTAIN"]]
    hits = [hit(r) for r in ans]
    ms = sorted(r["ms"] for r in rows)
    p = lambda q: ms[min(len(ms) - 1, int(q * len(ms)))] if ms else 0
    out = {
        "n": len(rows), "answerable": len(ans), "unanswerable": len(unans),
        "answer_in_top5": round(sum(hits) / max(1, len(hits)), 3),
        "false_abstain": round(sum(r["abstain"] for r in ans) / max(1, len(ans)), 3),
        "correct_abstain": round(sum(r["abstain"] for r in unans) / max(1, len(unans)), 3),
        "p50_ms": p(0.5), "p95_ms": p(0.95),
        "errors": sum(1 for r in rows if r.get("error")),
    }
    cats = {}
    for c in sorted({r["cat"] for r in rows}):
        sub = [r for r in ans if r["cat"] == c]
        if sub:
            cats[c] = round(sum(bool(hit(r)) for r in sub) / len(sub), 3)
    out["by_cat_hit"] = cats
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(os.path.basename(path), json.dumps(summarize(path)))
