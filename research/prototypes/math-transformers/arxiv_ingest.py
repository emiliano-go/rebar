#!/usr/bin/env python3
"""Fresh arXiv ingestion for the math-transformers cycle.

Queries the arXiv API across math-of-transformers topics, keeps 2026 records,
dedupes by arXiv id, and writes a TSV (id, published, title, summary) plus a
short per-query count report.
"""
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import json
import sys
import time

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

QUERIES = [
    ("attn-kernel", 'all:"attention" AND all:"kernel"'),
    ("assoc-memory", 'all:"associative memory" AND all:"transformer"'),
    ("linear-attn", 'all:"linear attention"'),
    ("state-space", 'all:"state space" AND all:"sequence"'),
    ("tropical", 'all:"tropical" AND all:"attention"'),
    ("energy", 'all:"energy-based" AND all:"transformer"'),
    ("grokking-induction", 'all:"grokking" OR all:"induction head"'),
    ("feature-map", 'all:"feature map" AND all:"attention"'),
    ("spectral", 'all:"spectral" AND all:"attention"'),
    ("equivariance", 'all:"equivariance" AND all:"transformer"'),
    ("token-mixing", 'all:"token mixing"'),
    ("depth-width", 'all:"depth" AND all:"width" AND all:"transformer"'),
    ("low-rank-attn", 'all:"low-rank" AND all:"attention"'),
    ("hopfield", 'all:"Hopfield" AND all:"attention"'),
    ("bilinear-attn", 'all:"bilinear" AND all:"attention"'),
    ("permutation", 'all:"permutation" AND all:"transformer"'),
]
DATE = "submittedDate:[202601010000 TO 202612212359]"
MAX = 30


def fetch(query, max_results=MAX):
    params = {
        "search_query": f"({query}) AND {DATE}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "rebar-research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse(raw):
    root = ET.fromstring(raw)
    out = []
    for e in root.findall("a:entry", NS):
        aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[-1]
        base = aid.split("v")[0]
        title = " ".join(e.find("a:title", NS).text.split())
        summary = " ".join(e.find("a:summary", NS).text.split())
        published = e.find("a:published", NS).text[:10]
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        out.append({"id": base, "version": aid, "published": published,
                    "title": title, "summary": summary, "categories": cats})
    return out


def main(outdir):
    allrec = {}
    counts = {}
    for name, q in QUERIES:
        try:
            recs = parse(fetch(q))
        except Exception as exc:  # noqa: BLE001
            counts[name] = f"ERROR {exc}"
            continue
        counts[name] = len(recs)
        for rec in recs:
            rec.setdefault("topics", [])
            if rec["id"] in allrec:
                allrec[rec["id"]]["topics"].append(name)
            else:
                rec["topics"] = [name]
                allrec[rec["id"]] = rec
        time.sleep(3)  # arXiv API asks for >=3s between calls
    ordered = sorted(allrec.values(), key=lambda r: r["published"], reverse=True)
    tsv = f"{outdir}/papers-scan.tsv"
    with open(tsv, "w") as f:
        f.write("arxiv\tpublished\ttopics\ttitle\tsummary\n")
        for r in ordered:
            f.write("\t".join([r["id"], r["published"], ",".join(r["topics"]),
                              r["title"], r["summary"]]) + "\n")
    with open(f"{outdir}/papers-scan-meta.json", "w") as f:
        json.dump({"queries": dict(QUERIES), "counts": counts,
                   "unique": len(ordered)}, f, indent=1)
    print(json.dumps({"counts": counts, "unique": len(ordered)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
