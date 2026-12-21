#!/usr/bin/env python3
"""Second fresh-ingestion pass: citation following + recent-only topic queries.

Reads the arXiv ids cited by this cycle's full-text papers (extracted from
their HTML bibliographies in the previous step) and asks the arXiv API for
their metadata; then runs a new topic batch restricted to the last six months
(2026-06-21 .. 2026-12-21).  Writes citation-follow.tsv and papers-scan2.tsv
next to papers-scan.tsv.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
CITED = ["2606.04651", "2311.18097", "2311.18092", "2312.00070", "2311.18106",
         "2403.01907", "2312.08244", "1504.00253", "2610.09056", "2612.18354",
         "2609.16183", "2608.25034"]
QUERIES = [
    ("needle", 'all:"needle in a haystack"'),
    ("long-recall", 'all:"long-context" AND all:"recall"'),
    ("kv-compress", 'all:"KV cache" AND all:"compression"'),
    ("streaming", 'all:"streaming" AND all:"attention"'),
    ("compressive", 'all:"compressive memory"'),
    ("recurrent-mem", 'all:"recurrent memory" AND all:"transformer"'),
    ("copying", 'all:"copying" AND all:"transformer"'),
    ("induction", 'all:"induction head"'),
]
DATE = "submittedDate:[202606210000 TO 202612212359]"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "rebar-research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse(raw):
    root = ET.fromstring(raw)
    out = []
    for e in root.findall("a:entry", NS):
        aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[-1]
        out.append({"id": aid.split("v")[0],
                    "published": e.find("a:published", NS).text[:10],
                    "title": " ".join(e.find("a:title", NS).text.split()),
                    "summary": " ".join(e.find("a:summary", NS).text.split())})
    return out


def write_tsv(path, recs):
    with open(path, "w") as f:
        f.write("arxiv\tpublished\ttopics\ttitle\tsummary\n")
        for r in recs:
            f.write("\t".join([r["id"], r["published"], ",".join(r.get("topics", [])),
                              r["title"], r["summary"]]) + "\n")


def main(outdir, suffix=""):
    os.makedirs(outdir, exist_ok=True)
    # 1. citation following, batched id_list
    cited = []
    for i in range(0, len(CITED), 10):
        batch = CITED[i:i + 10]
        raw = get(API + "?id_list=" + ",".join(batch) + "&max_results=10")
        for r in parse(raw):
            r["topics"] = ["cited"]
            cited.append(r)
        time.sleep(3)
    write_tsv(os.path.join(outdir, f"citation-follow{suffix}.tsv"), cited)
    # 2. recent-only topic queries
    seen, allrec, counts = set(), [], {}
    for name, q in QUERIES:
        params = {"search_query": f"({q}) AND {DATE}", "start": 0,
                  "max_results": 25, "sortBy": "relevance", "sortOrder": "descending"}
        try:
            recs = parse(get(API + "?" + urllib.parse.urlencode(params)))
        except Exception as exc:  # noqa: BLE001
            counts[name] = f"ERROR {exc}"
            continue
        counts[name] = len(recs)
        for r in recs:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            r["topics"] = [name]
            allrec.append(r)
        time.sleep(3)
    allrec.sort(key=lambda r: r["published"], reverse=True)
    write_tsv(os.path.join(outdir, f"papers-scan2{suffix}.tsv"), allrec)
    with open(os.path.join(outdir, f"papers-scan2{suffix}-meta.json"), "w") as f:
        json.dump({"queries": dict(QUERIES), "counts": counts,
                   "cited": len(cited), "recent_unique": len(allrec)}, f, indent=1)
    print(json.dumps({"cited": len(cited), "recent_unique": len(allrec),
                      "counts": counts}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".", sys.argv[2] if len(sys.argv) > 2 else "")
