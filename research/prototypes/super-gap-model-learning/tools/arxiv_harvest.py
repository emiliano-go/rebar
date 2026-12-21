"""Harvest arXiv metadata for the super-gap-model-learning scan.

Writes data/papers.json (id, title, abstract, dates, categories, authors) and
data/index.tsv. Network access is the only requirement; no paper text is stored.
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

QUERIES = [
    'self-play AND language AND model',
    'synthetic data AND language model',
    'self-distillation AND language',
    'distillation AND byte',
    'reinforcement learning AND verifiable reward',
    'mixture of experts AND small',
    'engram AND memory',
    'test-time training AND language',
    'fast weights AND memory',
    'product key memory',
    'byte-level AND language model',
    'data pruning AND language model',
    'curriculum learning AND language model',
    'program synthesis AND distillation',
    'compiler AND small language model',
    'latent reasoning AND language model',
    'multi-token prediction',
    'diffusion language model',
    'hypernetwork AND weights',
    'continual learning AND language model',
    'scaling law AND small model',
    'copy mechanism AND pointer',
    'grammar-constrained AND generation',
    'mixture of depths',
    'retrieval-augmented AND training',
    'code data AND pretraining',
    'knowledge distillation AND student',
    'tokenizer-free',
    'associative recall AND transformer',
    'memory layers AND language model',
    'world model AND language model',
    'expert iteration',
    'process supervision',
    'synthetic reasoning data',
    'length generalization',
    'compositional generalization AND transformer',
    'data curriculum AND pretraining',
    'optimizer AND small model',
    'sparse memory AND transformer',
    'adaptive computation AND transformer',
]


def fetch(query, max_results=100, start=0):
    q = urllib.parse.quote(query)
    url = "%s?search_query=%s&start=%d&max_results=%d&sortBy=submittedDate&sortOrder=descending" % (
        API, q, start, max_results)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "super-gap-model-learning/0.1 (academic research)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write("retry %d %s: %s\n" % (attempt, query, e))
            time.sleep(20 * (attempt + 1))
    return b""


def parse(xml, query):
    out = []
    root = ET.fromstring(xml)
    for e in root.findall("a:entry", NS):
        eid = e.find("a:id", NS).text.rsplit("/", 1)[-1]
        eid = re.sub(r"v\d+$", "", eid)
        title = " ".join(e.find("a:title", NS).text.split())
        abstract = " ".join(e.find("a:summary", NS).text.split())
        published = e.find("a:published", NS).text[:10]
        updated = e.find("a:updated", NS).text[:10]
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        prim = e.find("arxiv:primary_category", NS)
        authors = [a.find("a:name", NS).text for a in e.findall("a:author", NS)]
        comment = e.find("arxiv:comment", NS)
        out.append({
            "id": eid, "title": title, "abstract": abstract,
            "published": published, "updated": updated,
            "categories": cats, "primary": prim.get("term") if prim is not None else (cats[0] if cats else ""),
            "authors": authors, "comment": comment.text if comment is not None else "",
            "query": query,
        })
    return out


def main():
    os.makedirs(DATA, exist_ok=True)
    seen_path = os.path.join(DATA, "papers.json")
    papers = {}
    if os.path.exists(seen_path):
        for p in json.load(open(seen_path)):
            papers[p["id"]] = p
    for q in QUERIES:
        xml = fetch(q)
        if not xml:
            continue
        got = parse(xml, q)
        new = 0
        for p in got:
            if p["id"] not in papers:
                papers[p["id"]] = p
                new += 1
        sys.stderr.write("%-50s %3d results %3d new\n" % (q, len(got), new))
        time.sleep(12)
    rows = sorted(papers.values(), key=lambda p: p["published"], reverse=True)
    json.dump(rows, open(seen_path, "w"), indent=0)
    with open(os.path.join(DATA, "index.tsv"), "w") as f:
        for p in rows:
            f.write("%s\t%s\t%s\t%s\n" % (p["id"], p["published"], p["primary"], p["title"]))
    print("wrote %d records" % len(rows))


if __name__ == "__main__":
    main()
