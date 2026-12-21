#!/usr/bin/env python3
"""Fresh arXiv scan for the decode-next direction.

Queries the arXiv API with a 6-month submittedDate window, records every
unique paper (id, title, date, categories, abstract) and prints the ones
whose abstract matches any of the mechanism keywords.

Run: python3 scan_arxiv.py --out cycle1.json [--queries q1 q2 ...]
"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
# 6 months before today (2026-12-21) -> 2026-06-21
WINDOW = "submittedDate:[202606210000 TO 202612212359]"

DEFAULT_QUERIES = [
    ('abs:"inference" AND abs:"CPU"', "inference CPU"),
    ('abs:"decoding" AND abs:"byte-level"', "byte-level decoding"),
    ('abs:"KV cache" AND abs:"inference"', "KV cache inference"),
    ('abs:"memory" AND abs:"language model" AND abs:"inference"', "memory LM inference"),
]


def fetch(query, max_results=40, tries=4):
    url = API + "?" + urllib.parse.urlencode(
        {"search_query": query, "start": 0, "max_results": max_results,
         "sortBy": "submittedDate", "sortOrder": "descending"})
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except Exception as e:  # rate limits show up as 429/503
            last = e
            time.sleep(6 * (k + 1))
    raise RuntimeError(f"arxiv query failed: {query}: {last}")


def parse(xml_bytes):
    out = []
    root = ET.fromstring(xml_bytes)
    for e in root.findall("a:entry", NS):
        aid = e.find("a:id", NS).text.strip()
        title = " ".join(e.find("a:title", NS).text.split())
        summary = " ".join(e.find("a:summary", NS).text.split())
        pub = e.find("a:published", NS).text.strip()
        cats = [c.attrib.get("term") for c in e.findall("a:category", NS)]
        out.append({"id": aid, "title": title, "published": pub,
                    "categories": cats, "abstract": summary})
    return out


KEYWORDS = [
    "engram", "n-gram", "lookup", "hash", "memory bank", "memoriz",
    "sparse", "routing", "early exit", "speculat", "draft", "SSM", "state space",
    "linear attention", "recurrent", "quantiz", "1.58", "ternary", "bit",
    "KV", "prefill", "batching", "scheduling", "disaggregat", "prefix cach",
    "grammar", "constrained", "structured", "vocabulary", "embedding", "tied",
    "low-rank", "LoRA", "distill", "prun", "offload", "NUMA", "SIMD", "AVX",
    "kernel", "matmul", "GEMV", "GEMM", "operator", "compil", "fuse", "pipel",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cycle1.json")
    ap.add_argument("--max", type=int, default=40)
    a = ap.parse_args()

    seen, records = set(), []
    for q, label in DEFAULT_QUERIES:
        full = f"({q}) AND {WINDOW}"
        try:
            papers = parse(fetch(full, a.max))
        except Exception as e:
            print(f"[scan] {label}: FAILED {e}")
            continue
        new = 0
        for p in papers:
            if p["id"] in seen:
                continue
            seen.add(p["id"])
            p["query"] = label
            records.append(p)
            new += 1
        print(f"[scan] {label}: {len(papers)} hits, {new} new")
        time.sleep(3)  # arXiv rate limit

    with open(a.out, "w") as f:
        json.dump(records, f, indent=1)
    print(f"[scan] {len(records)} unique papers -> {a.out}")

    for p in records:
        blob = (p["title"] + " " + p["abstract"]).lower()
        hits = sorted({k for k in KEYWORDS if k.lower() in blob})
        if hits:
            print(f"\n{p['id']}  {p['published'][:10]}  [{','.join(hits[:6])}]\n  {p['title']}")


if __name__ == "__main__":
    main()
