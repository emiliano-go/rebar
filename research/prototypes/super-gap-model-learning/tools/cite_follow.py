"""Follow the citation graph of selected recent papers (Semantic Scholar).

For each arXiv id: fetch its references with title/date, keep the ones that are
recent (default: posted after a cutoff) and relevant to the scan's themes,
record them in data/citations.json, and print a compact list. No paper text is
stored; abstracts of the kept ids can then be pulled from the arXiv API.

Usage: python3 tools/cite_follow.py 2612.29096 2612.25461
"""
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CUTOFF = "2026-06-21"
FIELDS = "title,externalIds,publicationDate"
THEMES = re.compile(
    r"memory|distill|self-play|curriculum|verif|quantiz|ternary|tiny|small|efficien|"
    r"engram|n-gram|test-time|scratchpad|reason|copy|sparse|expert|router|byte|"
    r"language model|transformer", re.I)


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "super-gap-model-learning/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main():
    ids = sys.argv[1:]
    path = os.path.join(DATA, "citations.json")
    store = json.load(open(path)) if os.path.exists(path) else {}
    for pid in ids:
        url = ("https://api.semanticscholar.org/graph/v1/paper/arXiv:%s/references"
               "?fields=%s&limit=100" % (pid, FIELDS))
        try:
            d = get(url)
        except Exception as e:  # noqa: BLE001
            print("FAIL", pid, e)
            continue
        kept = []
        for item in d.get("data", []):
            p = item.get("citedPaper") or {}
            ax = (p.get("externalIds") or {}).get("ArXiv")
            date = p.get("publicationDate") or ""
            title = p.get("title") or ""
            if not ax or not title:
                continue
            recent = date >= CUTOFF
            if recent and THEMES.search(title):
                kept.append({"id": ax, "title": title, "date": date})
        store[pid] = kept
        print("\n%s -> %d references, %d kept (recent relevant)" % (pid, len(d.get("data", [])), len(kept)))
        for k in kept[:12]:
            print("   %s %s %s" % (k["id"], k["date"], k["title"][:95]))
    json.dump(store, open(path, "w"), indent=1)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
