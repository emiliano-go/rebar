#!/usr/bin/env python3
"""Targeted arXiv harvest for hybrid systems: deterministic organs + learned
models + certificates + retrieval/planning + decoding constraints + state.

Writes papers.jsonl (one record per unique arXiv id) and prints a triage table.
No network is used by the rest of this directory's prototypes.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"

QUERIES = [
    'all:"neuro-symbolic" AND all:"language model" AND all:verification',
    'all:"proof-carrying" AND all:generation',
    'all:counterfactual AND all:"retrieval-augmented generation"',
    'all:"self-verification" AND all:"language model"',
    'all:"constrained decoding" AND all:"tool calling"',
    'all:"agent memory" AND all:controller',
    'all:"speculative decoding" AND all:structured',
    'all:abstention AND all:calibration AND all:LLM',
    'all:"program-aided" AND all:"language model"',
    'all:"multi-view" AND all:answer AND all:consensus',
    'all:"semantic entropy" AND all:hallucination',
    'all:"knowledge graph" AND all:retrieval AND all:planning AND all:LLM',
    'all:"test-time compute" AND all:verifier',
    'all:"memory-augmented" AND all:transformer AND all:state',
    'all:grammar AND all:"function calling"',
    'all:"execution feedback" AND all:"tool call"',
    'all:"certificate" AND all:LLM AND all:reasoning',
    'all:"evidence" AND all:provenance AND all:"long-term memory"',
]

BASE = "http://export.arxiv.org/api/query?"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "papers.jsonl")


def fetch(query: str, max_results: int = 40) -> list[dict]:
    url = BASE + urllib.parse.urlencode(
        {"search_query": query, "start": 0, "max_results": max_results,
         "sortBy": "relevance"}
    )
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
            break
        except Exception as exc:  # rate limit / transient
            wait = 8 * (attempt + 1)
            print(f"  retry after {wait}s: {type(exc).__name__}", file=sys.stderr)
            time.sleep(wait)
    else:
        return []
    root = ET.fromstring(raw)
    out = []
    for e in root.findall(ATOM + "entry"):
        aid = (e.findtext(ATOM + "id") or "").rsplit("/abs/", 1)[-1]
        out.append({
            "id": aid,
            "title": " ".join((e.findtext(ATOM + "title") or "").split()),
            "abstract": " ".join((e.findtext(ATOM + "summary") or "").split()),
            "published": e.findtext(ATOM + "published") or "",
            "updated": e.findtext(ATOM + "updated") or "",
            "categories": [c.get("term") for c in e.findall(ATOM + "category")],
            "query": query,
        })
    return out


def main() -> int:
    seen: dict[str, dict] = {}
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            r = json.loads(line)
            seen[r["id"]] = r
    for q in QUERIES:
        recs = fetch(q)
        new = 0
        for r in recs:
            if r["id"] not in seen:
                r["queries"] = [q]
                seen[r["id"]] = r
                new += 1
            elif q not in seen[r["id"]].get("queries", []):
                seen[r["id"]].setdefault("queries", []).append(q)
        print(f"{len(recs):3d} hits, {new:3d} new  {q}")
        time.sleep(3.0)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in sorted(seen.values(), key=lambda x: x["id"]):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    years = {}
    for r in seen.values():
        years[r["published"][:4]] = years.get(r["published"][:4], 0) + 1
    print(f"\n{len(seen)} unique papers -> {OUT}; by year {dict(sorted(years.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
