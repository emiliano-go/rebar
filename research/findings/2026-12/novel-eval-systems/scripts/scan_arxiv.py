#!/usr/bin/env python3
"""Bounded arXiv scan for the novel-eval-systems research thread.

Writes paper_scan.jsonl (one record per unique paper) next to this script's
parent directory. Deterministic, CPU-only, no model calls.
"""
import json, pathlib, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

OUT = pathlib.Path(__file__).resolve().parent.parent / "paper_scan.jsonl"
API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

QUERIES = [
    'all:"LLM judge" AND all:evaluation',
    'all:"judge ensemble" OR all:"judge panel"',
    'all:"judge cascade" OR all:"LLM cascade"',
    'all:"conformal prediction" AND all:"language model"',
    'all:"conformal risk control"',
    'all:"selective prediction" AND all:calibration',
    'all:"inter-rater agreement" AND all:evaluation',
    'all:"semantic equivalence" AND all:answer',
    'all:"benchmark contamination" OR all:"data leakage"',
    'all:McNemar AND all:benchmark',
    'all:"paired bootstrap" AND all:evaluation',
    'all:"confidence interval" AND all:benchmark AND all:"language model"',
    'all:"evaluation harness" AND all:reproducibility',
    'all:calibration AND all:"language model" AND all:evaluation',
    'all:"uncertainty quantification" AND all:evaluation',
    'all:"tool calling" AND all:benchmark',
    'all:"long-context" AND all:memory AND all:benchmark',
    'all:"answer normalization" OR all:"answer canonicalization"',
    'all:"rubric" AND all:judge AND all:bias',
    'all:"judge agreement" AND all:"human evaluation"',
]

def fetch(q, n=30):
    params = {"search_query": q, "start": 0, "max_results": n,
              "sortBy": "submittedDate", "sortOrder": "descending"}
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "research-scan/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read()

def main():
    seen, rows = {}, []
    for q in QUERIES:
        try:
            root = ET.fromstring(fetch(q))
        except Exception as e:  # record and continue; a failed query is not silence
            print("QUERY FAILED", q, e)
            time.sleep(3)
            continue
        for e in root.findall("a:entry", NS):
            aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[-1].split("v")[0]
            if aid in seen:
                seen[aid]["queries"].append(q)
                continue
            pub = e.find("a:published", NS).text
            rec = {
                "id": aid,
                "title": re.sub(r"\s+", " ", e.find("a:title", NS).text).strip(),
                "published": pub,
                "updated": e.find("a:updated", NS).text,
                "summary": re.sub(r"\s+", " ", e.find("a:summary", NS).text).strip(),
                "categories": [c.get("term") for c in e.findall("a:category", NS)],
                "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)][:6],
                "queries": [q],
            }
            seen[aid] = rec
            rows.append(rec)
        print(f"{len(rows):4d} unique after {q[:60]!r}")
        time.sleep(3)
    rows.sort(key=lambda r: r["published"], reverse=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    recent = [r for r in rows if r["published"] >= "2025-12-20"]
    print(f"wrote {len(rows)} unique papers ({len(recent)} in last 12 months) -> {OUT}")

if __name__ == "__main__":
    main()
