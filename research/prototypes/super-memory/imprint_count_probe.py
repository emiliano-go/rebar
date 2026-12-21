#!/usr/bin/env python3
"""Imprint-entry count probe: can the structured memory's entries be bound to a
count question by content overlap?

Complements count_probe.py (raw docs). Uses the saved per-case imprint.json,
filters entries by overlap with the question's content words, and compares the
entry count / distinct-key count / session count to the gold count.

CPU only, stdlib. Writes imprint-count-probe.json.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

MAIN = Path("/home/eclipse/Documents/GitHub/rebar")
ROWS = MAIN / "research/lme_llm_judge/qa_bench_main_full_local.json"
IMP = Path("/data/agent-work/tmp/lme_qa_llm_judge_full")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/imprint-count-probe.json")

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


def main():
    rows = json.loads(ROWS.read_text())["rows"]
    ms = [r for r in rows if r["type"] == "multi-session" and not r["abst"]]
    ms = [r for r in ms if re.search(r"how many|number of", r["question"], re.I)]
    res = []
    for r in ms:
        gold = str(r["gold"]).strip()
        if not gold.isdigit():
            continue
        g = int(gold)
        p = IMP / f"qa_{r['index']:04d}" / "data/users/default/imprint.json"
        if not p.exists():
            continue
        imp = json.loads(p.read_text())
        words = content(r["question"])
        hits = []
        for e in imp.get("entries", []):
            blob = f"{e.get('key','')} {e.get('value','')} {e.get('text','')}".lower()
            sw = {stem(w) for w in re.findall(r"[a-z]+", blob)}
            ov = len(words & sw)
            if ov:
                hits.append((ov, e))
        for thr in (1, 2):
            sel = [e for ov, e in hits if ov >= thr]
            res.append({"qid": r["qid"], "gold": g, "thr": thr,
                        "entries": len(sel),
                        "keys": len({e.get("key") for e in sel}),
                        "sessions": len({tuple(pr.get("path")) for e in sel for pr in e.get("provenance", [])}),
                        "entry_exact": len(sel) == g,
                        "key_exact": len({e.get("key") for e in sel}) == g})
    for thr in (1, 2):
        xs = [x for x in res if x["thr"] == thr]
        n = len(xs)
        print(f"thr={thr} n={n} entry_exact={sum(x['entry_exact'] for x in xs)/n:.3f} "
              f"key_exact={sum(x['key_exact'] for x in xs)/n:.3f} "
              f"mean_entry_err={sum(abs(x['entries']-x['gold']) for x in xs)/n:.2f} "
              f"mean_key_err={sum(abs(x['keys']-x['gold']) for x in xs)/n:.2f}")
    OUT.write_text(json.dumps({"rows": res}, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
