"""Runs one system over one split and writes per-question results.

  run_eval.py SYSTEM SPLIT   SYSTEM = find (organ/web_find) | baseline (web_fetch.condense)
Metrics (computed by score.py): answer-in-top-5 passages, abstention on unanswerable,
false abstention on answerable, latency p50/p95.
"""
import json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))


def run_find(q):
    from organ import web_find
    r = web_find.find(q)
    texts = [p.text for p in r.passages[:5]]
    return {"abstain": r.abstain, "confidence": r.confidence,
            "top": [{"text": p.text, "url": p.url, "title": p.title, "date": p.date,
                     "from_snippet": p.from_snippet} for p in r.passages[:5]],
            "texts": texts, "diag": {k: v for k, v in r.diagnostics.items() if k != "terms"}}


def run_baseline(q):
    from tool_system import web_fetch
    status, value, prov, hits = web_fetch.condense(q)
    texts = [str(value or "")] + [h.get("snippet", "") for h in (hits or [])[:4]]
    top = [{"text": str(value or ""), "url": prov or "", "title": "", "date": None, "from_snippet": False}]
    top += [{"text": h.get("snippet", ""), "url": h.get("url", ""), "title": h.get("title", ""),
             "date": None, "from_snippet": True} for h in (hits or [])[:4]]
    return {"abstain": status == "abstain", "confidence": None, "top": top[:5], "texts": texts[:5],
            "diag": {"status": status}}


def main():
    system, split = sys.argv[1], sys.argv[2]
    qs = [json.loads(l) for l in open(os.path.join(HERE, "questions.jsonl"))]
    qs = [r for r in qs if r["split"] == split]
    if len(sys.argv) > 3:
        qs = qs[: int(sys.argv[3])]
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s-%s.jsonl" % (system, split))
    run = run_find if system == "find" else run_baseline
    with open(path, "w") as fh:
        for r in qs:
            t0 = time.time()
            try:
                res = run(r["q"])
                err = None
            except Exception as exc:  # loud: recorded in the result, the run continues
                res = {"abstain": True, "confidence": None, "top": [], "texts": [], "diag": {}}
                err = "%s: %s" % (exc.__class__.__name__, exc)
            res.update({"id": r["id"], "cat": r["cat"], "q": r["q"], "gold": r["gold"],
                        "ms": round(1000 * (time.time() - t0)), "error": err})
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            print(r["id"], r["cat"], "abstain" if res["abstain"] else "answer", res["ms"], err or "", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
