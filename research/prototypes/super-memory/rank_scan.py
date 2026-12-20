#!/usr/bin/env python3
"""Rank harvested papers for deep reading, excluding IDs already covered by
sibling findings. Prints a compact shortlist; writes nothing."""
import json
import re
from pathlib import Path

SCAN = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/scan.json")
SIBLINGS = Path("/home/eclipse/Documents/GitHub/rebar/research/findings/2026-12")
FOCUS = [
    ("answer-formation", 5, r"answer (selection|formation|verification|aggregation)|evidence sufficiency|answerable|abstain|reader|verifier|judge"),
    ("multi-session", 5, r"multi-session|multi session|cross-session|session|conversational memory|long-term memory|long-horizon"),
    ("temporal", 4, r"temporal|time-aware|dated|timestamp|chronolog|recency|knowledge update|supersed"),
    ("authority-conflict", 4, r"authorit|conflict|contradict|supersed|revoc|validity|provenance|trust"),
    ("preference", 3, r"preference|persona|rubric|personaliz"),
    ("aggregation", 4, r"aggregat|count|summariz|set-level|composition|multi-hop|reasoning over memory"),
    ("retrieval", 3, r"retriev|rerank|recall|index|graph memory|memory bank"),
    ("memory-architecture", 3, r"memory (system|architecture|module|organ)|agent memory|episodic|semantic memory|consolidat|forget"),
    ("long-context", 2, r"long.context|context window|kv cache|compression|context length"),
    ("benchmark", 2, r"LongMemEval|LoCoMo|MemoryBench|PersonaMem|MemBench|benchmark"),
]


def existing_ids():
    ids = set()
    for p in SIBLINGS.glob("*/papers-read.md"):
        text = p.read_text(errors="ignore")
        ids.update(re.findall(r"\b(2[0-9]{3}\.[0-9]{4,5})\b", text))
    return ids


def main():
    data = json.loads(SCAN.read_text())
    papers = data["papers"]
    seen = existing_ids()
    scored = []
    for p in papers:
        blob = (p["title"] + " " + p["summary"]).lower()
        score, tags = 0, []
        for tag, w, pat in FOCUS:
            n = len(re.findall(pat, blob))
            if n:
                score += w * min(n, 3)
                tags.append(tag)
        # recency boost within the window
        if p["published"] >= "2026-06-01":
            score += 3
        if p["published"] >= "2026-09-01":
            score += 2
        if p["id"].split("v")[0] not in seen:
            score += 2
        scored.append((score, p, tags, p["id"].split("v")[0] in seen))
    scored.sort(key=lambda x: -x[0])
    print(f"papers={len(papers)} already_in_sibling_findings={sum(1 for s in scored if s[3])} new={sum(1 for s in scored if not s[3])}")
    for score, p, tags, seen_before in scored[:120]:
        mark = "old" if seen_before else "NEW"
        print(f"{p['id']}\t{p['published']}\t{score}\t{mark}\t{','.join(tags[:4])}\t{p['title'][:110]}")


if __name__ == "__main__":
    main()
