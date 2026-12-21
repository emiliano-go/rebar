#!/usr/bin/env python3
"""Keyword-conditioned count probe on multi-session count rows.

For each count question, filter evidence sentences by content-word overlap
with the question, then try simple counts (matching sentences, sessions,
distinct dates). Gold is used only for scoring. If a deterministic count gets
close, event extraction is the bottleneck; if not, semantic matching is.

CPU only, stdlib, no model. Writes count-probe.json.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

MAIN = Path("/home/eclipse/Documents/GitHub/rebar")
ROWS = MAIN / "research/lme_llm_judge/qa_bench_main_full_local.json"
DOCS = Path("/data/agent-work/tmp/lme_qa_llm_judge_full")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/count-probe.json")

STOP = set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all""".split())


def stem(w):
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content(q):
    return {stem(w) for w in re.findall(r"[a-z]+", q.lower()) if w not in STOP and len(w) > 2}


def docs_for(idx):
    d = DOCS / f"qa_{idx:04d}" / "docs"
    return [p.read_text(errors="ignore") for p in sorted(d.glob("*.md"))] if d.exists() else []


def sents(text):
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 12]


def main():
    rows = json.loads(ROWS.read_text())["rows"]
    ms = [r for r in rows if r["type"] == "multi-session" and not r["abst"]]
    ms = [r for r in ms if re.search(r"how many|number of", r["question"], re.I)]
    res = []
    for r in ms:
        gold = str(r["gold"]).strip()
        g = int(gold) if gold.isdigit() else None
        if g is None:
            continue
        words = content(r["question"])
        docs = docs_for(r["index"])
        per_sess = []
        for text in docs:
            hit = 0
            for s in sents(text):
                sw = {stem(w) for w in re.findall(r"[a-z]+", s.lower())}
                if len(words & sw) >= 2:
                    hit += 1
            per_sess.append(hit)
        total = sum(per_sess)
        cands = {total, sum(1 for x in per_sess if x), len(set(per_sess))}
        cands |= {min(total, k) for k in (1, 2, 3)}
        res.append({"qid": r["qid"], "gold": g, "total": total,
                    "sessions": sum(1 for x in per_sess if x),
                    "hit": g in cands, "exact_total": g == total,
                    "exact_sessions": g == sum(1 for x in per_sess if x)})
    n = len(res)
    print("n", n)
    print("gold in candidate set", round(sum(x["hit"] for x in res) / n, 4))
    print("gold == matching sentences", round(sum(x["exact_total"] for x in res) / n, 4))
    print("gold == matching sessions", round(sum(x["exact_sessions"] for x in res) / n, 4))
    print("mean |gold - matching sentences|", round(sum(abs(x["gold"] - x["total"]) for x in res) / n, 3))
    OUT.write_text(json.dumps({"n": n, "rows": res}, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
