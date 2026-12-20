#!/usr/bin/env python3
"""Harvest arXiv metadata for the super-transformers research sweep.

Queries the arXiv API for a recent window (2025-12..2026-12) and an all-time
foundational pass per topic, dedupes by base arXiv id, and writes
data/papers.json plus data/index.tsv for triage.

Usage: python3 arxiv_harvest.py [--recent-only]
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RECENT = "submittedDate:[202512010000 TO 202612312359]"

# (group, query, max_results, date_filter)
QUERIES = [
    ("byte", 'all:"byte-level"', 80, True),
    ("byte", 'all:"tokenizer-free" OR all:"token-free"', 40, True),
    ("small", 'all:"small language model" OR all:"tiny language model" OR all:"small models"', 80, True),
    ("moe", 'all:"mixture of experts"', 80, True),
    ("attn", 'all:"linear attention" OR all:"efficient attention" OR all:"sparse attention"', 80, True),
    ("ssm", 'all:"state space model" OR all:"recurrent" AND all:"language model"', 80, True),
    ("pos", 'all:"positional encoding" OR all:"length generalization" OR all:"rotary position"', 80, True),
    ("distill", 'all:"knowledge distillation" AND all:"language model"', 80, True),
    ("quant", 'all:"quantization" AND all:"language model"', 60, True),
    ("long", 'all:"long context" AND all:"efficient"', 60, True),
    ("data", 'all:"curriculum" AND all:"language model" OR all:"data mixture"', 60, True),
    ("speed", 'all:"speculative decoding" OR all:"inference efficiency"', 60, True),
    ("tie", 'all:"weight tying" OR all:"parameter sharing" OR all:"low-rank"', 50, True),
    ("arch", 'all:"transformer" AND all:"architecture" AND all:"language model"', 80, True),
    ("mech", 'all:"induction heads" OR all:"in-context learning" AND all:"mechanism"', 50, True),
    ("ngram", 'all:"n-gram" AND all:"language model" OR all:"engram"', 50, True),
    ("byte", 'all:"byte-level" AND all:"transformer"', 40, False),
    ("byte", 'ti:"ByT5" OR ti:"tokenization" AND ti:"bytes"', 30, False),
    ("small", 'ti:"scaling law" AND all:"small"', 30, False),
    ("moe", 'ti:"Switch Transformer" OR ti:"Mixtral" OR ti:"sparsely-gated"', 30, False),
    ("attn", 'ti:"Mamba" OR ti:"RWKV" OR ti:"Performer" OR ti:"FlashAttention"', 40, False),
    ("pos", 'ti:"RoPE" OR ti:"ALiBi" OR ti:"Rotary Position Embedding" OR ti:"length generalization"', 40, False),
    ("distill", 'ti:"DistilBERT" OR ti:"MiniLM" OR ti:"TinyBERT" OR ti:"distillation"', 40, False),
    ("quant", 'ti:"GPTQ" OR ti:"AWQ" OR ti:"LLM.int8" OR ti:"quantization"', 40, False),
    ("speed", 'ti:"speculative decoding" OR ti:"Medusa" OR ti:"EAGLE"', 30, False),
    ("arch", 'ti:"Universal Transformer" OR ti:"deep equilibrium" OR ti:"gated attention" OR ti:"GLU variants"', 30, False),
    ("mech", 'ti:"induction heads" OR ti:"in-context learning" AND ti:"transformers"', 30, False),
    ("ngram", 'ti:"kenlm" OR ti:"n-gram" OR ti:"retrieval-augmented"', 30, False),
]


def fetch(query, max_results, date_filter, retries=3):
    q = f"({query}) AND {RECENT}" if date_filter else query
    params = {
        "search_query": q,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
            return ET.fromstring(raw)
        except Exception as exc:  # noqa: BLE001 - transient network errors
            if attempt == retries - 1:
                print(f"  FAIL {query[:60]}: {exc}", file=sys.stderr)
                return None
            wait = 30 * (attempt + 1) if "429" in str(exc) else 5 * (attempt + 1)
            print(f"  retry in {wait}s ({exc})", flush=True)
            time.sleep(wait)


def parse(root):
    out = []
    if root is None:
        return out
    for entry in root.findall("a:entry", NS):
        eid = entry.findtext("a:id", default="", namespaces=NS)
        base = eid.rsplit("/abs/", 1)[-1]
        base = base.split("v")[0] if base else base
        title = " ".join(entry.findtext("a:title", default="", namespaces=NS).split())
        abstract = " ".join(entry.findtext("a:summary", default="", namespaces=NS).split())
        published = entry.findtext("a:published", default="", namespaces=NS)[:10]
        updated = entry.findtext("a:updated", default="", namespaces=NS)[:10]
        cats = [c.get("term") for c in entry.findall("a:category", NS)]
        primary = entry.find("{http://arxiv.org/schemas/atom}primary_category")
        comment = entry.findtext("{http://arxiv.org/schemas/atom}comment", default="") or ""
        authors = [a.findtext("a:name", default="", namespaces=NS) for a in entry.findall("a:author", NS)]
        out.append(
            {
                "id": base,
                "title": title,
                "abstract": abstract,
                "published": published,
                "updated": updated,
                "categories": cats,
                "primary": primary.get("term") if primary is not None else "",
                "comment": " ".join(comment.split()),
                "authors": authors[:6],
            }
        )
    return out


def main():
    recent_only = "--recent-only" in sys.argv
    os.makedirs(DATA, exist_ok=True)
    papers = {}
    merged = os.path.join(DATA, "papers.json")
    if os.path.exists(merged) and "--fresh" not in sys.argv:
        with open(merged) as fh:
            papers = {p["id"]: p for p in json.load(fh)}
    groups = {}
    failed = []
    for group, query, n, date_filter in QUERIES:
        if recent_only and not date_filter:
            continue
        print(f"[{group}] {query[:70]} (n={n}, recent={date_filter})", flush=True)
        root = fetch(query, n, date_filter)
        got = parse(root)
        if root is None:
            failed.append(query)
        print(f"  -> {len(got)}", flush=True)
        for p in got:
            rec = papers.setdefault(p["id"], {**p, "groups": []})
            if group not in rec["groups"]:
                rec["groups"].append(group)
            groups.setdefault(group, set()).add(p["id"])
        time.sleep(6.0)
    ordered = sorted(papers.values(), key=lambda r: r["published"], reverse=True)
    with open(os.path.join(DATA, "papers.json"), "w") as fh:
        json.dump(ordered, fh)
    with open(os.path.join(DATA, "index.tsv"), "w") as fh:
        for r in ordered:
            fh.write(f"{r['id']}\t{r['published']}\t{r['primary']}\t{r['title']}\n")
    print(f"total unique papers: {len(ordered)}")


if __name__ == "__main__":
    main()
