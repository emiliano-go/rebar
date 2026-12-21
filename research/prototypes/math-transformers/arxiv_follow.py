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
CITED = ["2509.22840", "2605.05189", "2605.10795", "2610.08592", "2609.22415",
         "2608.14691", "2610.14219", "2608.11173", "2510.27258", "2501.12352",
         "2505.19488", "2501.00663", "2510.05554", "2507.06211", "2505.23666",
         "1504.00253", "2402.01032", "2307.08621", "2312.06635", "1705.01171"]
QUERIES = [
    ("maxplus-memory", 'all:"max-plus" AND all:"memory"'),
    ("tropical-nn", 'all:"tropical" AND all:"neural"'),
    ("convex-hull", 'all:"convex hull" AND all:"attention"'),
    ("support-fn", 'all:"support function" AND all:"learning"'),
    ("logsumexp", 'all:"log-sum-exp" AND all:"attention"'),
    ("entropic-ot", 'all:"entropic" AND all:"optimal transport" AND all:"attention"'),
    ("assoc-capacity", 'all:"associative memory" AND all:"capacity"'),
    ("kernel-reg", 'all:"kernel regression" AND all:"attention"'),
    ("linear-recall", 'all:"linear attention" AND all:"recall"'),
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


def main(outdir):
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
    write_tsv(os.path.join(outdir, "citation-follow.tsv"), cited)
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
    write_tsv(os.path.join(outdir, "papers-scan2.tsv"), allrec)
    with open(os.path.join(outdir, "papers-scan2-meta.json"), "w") as f:
        json.dump({"queries": dict(QUERIES), "counts": counts,
                   "cited": len(cited), "recent_unique": len(allrec)}, f, indent=1)
    print(json.dumps({"cited": len(cited), "recent_unique": len(allrec),
                      "counts": counts}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
