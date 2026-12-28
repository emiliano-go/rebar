"""Where does the web lane lose the answer? Scores each stage on the eval/web_lane questions.

  stage_eval.py CACHE_DIR OUT.json [dev|test|heldout|SET.jsonl] [limit]

Search results and pages are cached in CACHE_DIR, so two runs of different code read the
same web. Stages for an answerable question: the gold is in a fetched page (page), in a
kept passage (kept), in the reply (reply). An unanswerable one is right when declined.
"""
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EVAL_ROOT") or os.path.abspath(os.path.join(HERE, "..", ".."))   # the tree under test
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
from organ import web_find, web_research  # noqa: E402
from tool_system import web_fetch  # noqa: E402


def cached(cache, kind, fn):
    def wrapped(*args):
        key = [a for a in args if not isinstance(a, float)]  # timeouts are not identity
        path = os.path.join(cache, kind, hashlib.sha1(repr(key).encode()).hexdigest() + ".json")
        if os.path.exists(path):
            with open(path) as fh:
                hit = json.load(fh)
        else:
            try:
                hit = {"ok": fn(*args)}
            except Exception as exc:  # a failure is not cached: a transient error must not stick
                raise OSError("%s: %s" % (type(exc).__name__, exc))
            with open(path, "w") as fh:
                json.dump(hit, fh)
        if "error" in hit:
            raise OSError(hit["error"])
        return hit["ok"]
    return wrapped


def percentile(values, p):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    return vals[min(len(vals) - 1, int(round(p / 100 * (len(vals) - 1))))]


def main():
    cache, out = sys.argv[1], sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "dev"
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    for kind in ("search", "page"):
        os.makedirs(os.path.join(cache, kind), exist_ok=True)
    web_find._search_one = cached(cache, "search", web_find._search_one)
    web_fetch._fetch_page = cached(cache, "page", web_fetch._fetch_page)
    texts = []
    real_to_sentences = web_find.to_sentences

    def to_sentences(page):
        texts.append(page["text"] or page["row"].get("snippet") or "")
        return real_to_sentences(page)

    web_find.to_sentences = to_sentences
    qs = []
    if split == "heldout" or split.endswith(".jsonl"):  # a Wikidata set (build_heldout.py): every row
        with open(split if split.endswith(".jsonl") else os.path.join(ROOT, "eval", "web_find", "heldout.jsonl")) as fh:
            qs = [json.loads(l) for l in fh]
    else:
        for name in ("web_lane/questions", "web_find/measures"):  # the lane's set, and numbers and measures
            with open(os.path.join(ROOT, "eval", name + ".jsonl")) as fh:
                qs += [q for q in map(json.loads, fh) if q["split"] == split]
    qs = qs[:limit]
    rows = []
    for q in qs:
        texts.clear()
        t0 = time.time()

        def has(text):
            return any(re.search(g, text, re.I) for g in q["gold"])

        try:
            if os.environ.get("REBAR_WEB_LOOP") == "1":  # the routed path: no pre-found passages
                res = web_research.run_find_research(q["q"], user="eval")
                kept_texts = res.get("kept_texts", [])
                find_abstain = res.get("status") != "done" and not kept_texts
            else:
                found = web_find.find(q["q"])
                res = web_research.run_find_research(q["q"], user="eval", found=found)
                kept_texts = [p.text for p in found.passages]
                find_abstain = found.abstain
        except RuntimeError as exc:
            rows.append({"id": q["id"], "answerable": q["answerable"], "error": str(exc)})
            continue
        steps = (res.get("diagnostics") or {}).get("web_loop") or []
        body = (res.get("value") or "").split("**Sources**")[0]
        answered = res.get("status") == "done"
        first = body.strip().split("\n")[0] if body.strip() else ""
        rows.append({
            "id": q["id"], "q": q["q"], "answerable": q["answerable"], "answered": answered,
            "page": q["answerable"] and has("\n".join(texts)),
            "kept": q["answerable"] and has("\n".join(kept_texts)),
            "reply": q["answerable"] and answered and has(body),
            "first": q["answerable"] and answered and has(first),
            "find_abstain": find_abstain, "value": body[:400], "s": round(time.time() - t0, 1),
            "kind": q.get("kind", q.get("cat")),
            # seconds in search, reading pages and judging (ranking included)
            "stages": {k: round(sum(x.get("took", 0) for x in steps if x["step"] == k), 2)
                       for k in ("search", "read", "judge")},
            "searches": (steps[-1].get("searches") if steps else None),
            "pages": (steps[-1].get("pages") if steps else None),
            "loop_status": (res.get("diagnostics") or {}).get("status"),
        })
        with open(out, "w") as fh:
            json.dump(rows, fh, indent=1)
    a = [r for r in rows if r["answerable"] and "error" not in r]
    u = [r for r in rows if not r["answerable"] and "error" not in r]
    print("%s answerable=%d page=%d kept=%d reply=%d wrong=%d declined=%d | unanswerable=%d declined=%d | errors=%d" % (
        split, len(a), sum(r["page"] for r in a), sum(r["kept"] for r in a), sum(r["reply"] for r in a),
        sum(r["answered"] and not r["reply"] for r in a), sum(not r["answered"] for r in a),
        len(u), sum(not r["answered"] for r in u), sum("error" in r for r in rows)))

    print(timing(rows))
    for stage in ("search", "read", "judge"):
        took = [r["stages"][stage] for r in rows if "stages" in r]
        print("  %s p50=%s p90=%s" % (stage, percentile(took, 50), percentile(took, 90)))

def timing(rows):
    secs = [r["s"] for r in rows if "error" not in r]
    srch = [r["searches"] for r in rows if r.get("searches") is not None]
    pgs = [r["pages"] for r in rows if r.get("pages") is not None]
    return ("seconds p50=%s p90=%s p95=%s | searches p50=%s p95=%s | pages p50=%s p95=%s" % (
        percentile(secs, 50), percentile(secs, 90), percentile(secs, 95), percentile(srch, 50), percentile(srch, 95),
        percentile(pgs, 50), percentile(pgs, 95)))


if __name__ == "__main__":
    main()
