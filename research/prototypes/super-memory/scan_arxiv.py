#!/usr/bin/env python3
"""Harvest memory/retrieval/long-context papers from the arXiv API.

Writes scan.json next to this file's findings directory. Stdlib only, CPU only.
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/scan.json")
API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
DATE = "submittedDate:[202512010000 TO 202612202359]"

QUERIES = [
    ("memory-core", f'(cat:cs.CL OR cat:cs.AI OR cat:cs.IR) AND abs:memory AND {DATE}'),
    ("long-term-memory", f'(cat:cs.CL OR cat:cs.AI) AND abs:"long-term memory" AND {DATE}'),
    ("agent-memory", f'(cat:cs.CL OR cat:cs.AI) AND abs:"agent memory" AND {DATE}'),
    ("retrieval", f'(cat:cs.CL OR cat:cs.IR) AND abs:retrieval AND abs:memory AND {DATE}'),
    ("long-context", f'(cat:cs.CL OR cat:cs.LG) AND abs:"long context" AND abs:memory AND {DATE}'),
    ("multi-session", f'(cat:cs.CL OR cat:cs.AI) AND abs:"multi-session" AND {DATE}'),
    ("conversational-memory", f'(cat:cs.CL) AND abs:"conversational memory" AND {DATE}'),
    ("temporal", f'(cat:cs.CL OR cat:cs.AI) AND abs:temporal AND abs:memory AND {DATE}'),
    ("preference", f'(cat:cs.CL OR cat:cs.AI) AND abs:preference AND abs:memory AND {DATE}'),
    ("conflict-authority", f'(cat:cs.CL OR cat:cs.AI) AND (abs:conflict OR abs:supersession OR abs:authority) AND abs:memory AND {DATE}'),
    ("aggregation", f'(cat:cs.CL OR cat:cs.AI) AND abs:aggregation AND (abs:memory OR abs:"question answering") AND {DATE}'),
    ("answer-formation", f'(cat:cs.CL) AND (abs:"answer selection" OR abs:"evidence sufficiency" OR abs:"answer formation" OR abs:verification) AND abs:memory AND {DATE}'),
    ("kv-memory", f'(cat:cs.LG OR cat:cs.CL) AND (abs:"KV cache" OR abs:"key-value cache" OR abs:"attention memory") AND {DATE}'),
    ("transformers-memory", f'(cat:cs.LG OR cat:cs.CL) AND abs:"memory" AND (abs:transformer OR abs:attention) AND {DATE}'),
    ("benchmarks", f'(cat:cs.CL) AND (abs:LongMemEval OR abs:LoCoMo OR abs:MemoryBench OR abs:PersonaMem OR abs:MemBench) AND {DATE}'),
    ("rag", f'(cat:cs.CL OR cat:cs.IR) AND abs:"retrieval-augmented" AND (abs:memory OR abs:"long-term") AND {DATE}'),
    ("compression", f'(cat:cs.CL) AND (abs:"context compression" OR abs:"memory compression" OR abs:consolidation) AND {DATE}'),
    ("graph-memory", f'(cat:cs.CL OR cat:cs.AI) AND abs:"memory graph" AND {DATE}'),
    ("forgetting", f'(cat:cs.CL OR cat:cs.AI) AND (abs:forgetting OR abs:consolidation OR abs:decay) AND abs:memory AND {DATE}'),
    ("multimodal-memory", f'(cat:cs.CL OR cat:cs.CV) AND abs:"multimodal memory" AND {DATE}'),
]


def fetch(query, max_results=120):
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "rebar-research-scan/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse(xml):
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("a:entry", NS):
        def text(tag):
            n = e.find("a:" + tag, NS)
            return re.sub(r"\s+", " ", n.text or "").strip() if n is not None else ""
        aid = text("id").rsplit("/", 1)[-1]
        out.append({
            "id": aid,
            "title": text("title"),
            "published": text("published")[:10],
            "updated": text("updated")[:10],
            "summary": text("summary"),
            "categories": [c.get("term") for c in e.findall("a:category", NS)],
            "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS) if a.find("a:name", NS) is not None],
        })
    return out


def main():
    import os
    queries = QUERIES[: int(os.environ.get("NQ", len(QUERIES)))]
    allp = {}
    hits = {}
    for name, q in queries:
        for attempt in range(4):
            try:
                xml = fetch(q)
                break
            except Exception as exc:  # rate limit / transient
                print(f"{name}: retry {attempt + 1} after {exc}", file=sys.stderr)
                time.sleep(8)
        else:
            print(f"{name}: FAILED", file=sys.stderr)
            continue
        entries = parse(xml)
        hits[name] = len(entries)
        for p in entries:
            p.setdefault("queries", []).append(name)
            if p["id"] in allp:
                allp[p["id"]]["queries"].append(name)
            else:
                allp[p["id"]] = p
        print(f"{name}: {len(entries)}", file=sys.stderr)
        # checkpoint after every successful query so a rate-limit kill loses nothing
        OUT.write_text(json.dumps({
            "date_range": DATE,
            "queries": dict(hits),
            "papers": list(allp.values()),
        }, indent=1))
        time.sleep(3.2)
    data = {
        "date_range": DATE,
        "queries": {k: v for k, v in hits.items()},
        "papers": list(allp.values()),
    }
    OUT.write_text(json.dumps(data, indent=1))
    print(f"total unique {len(allp)} -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
