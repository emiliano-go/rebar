"""Harvest a few extra arXiv queries into data/papers.json (incremental).

Usage: python3 tools/harvest_more.py "query one" "query two" ...
Reuses the fetch/parse helpers of arxiv_harvest.py and keeps existing records.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arxiv_harvest import DATA, fetch, parse  # noqa: E402


def main():
    queries = sys.argv[1:]
    path = os.path.join(DATA, "papers.json")
    papers = {p["id"]: p for p in json.load(open(path))} if os.path.exists(path) else {}
    for q in queries:
        xml = fetch(q)
        if not xml:
            print("no result for", q)
            continue
        got = parse(xml, q)
        new = 0
        for p in got:
            if p["id"] not in papers:
                papers[p["id"]] = p
                new += 1
        print("%-55s %3d results %3d new" % (q, len(got), new))
        time.sleep(12)
    rows = sorted(papers.values(), key=lambda p: p["published"], reverse=True)
    json.dump(rows, open(path, "w"), indent=0)
    print("wrote", len(rows), "records")


if __name__ == "__main__":
    main()
