#!/usr/bin/env python3
"""Fetch arXiv papers (HTML preferred, PDF fallback) and build compact digests.

Usage:
  python3 fetch_papers.py 2506.01234 2505.09876 ...   # explicit ids
  python3 fetch_papers.py --from-triage N              # top N triaged papers

Outputs data/text/<id>.txt (full text) and data/digest/<id>.md (compact digest).
Skips ids that already have a digest.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
TEXT = os.path.join(DATA, "text")
DIGEST = os.path.join(DATA, "digest")
UA = {"User-Agent": "Mozilla/5.0 (research paper reader; contact: research@example.org)"}
KEEP = re.compile(
    r"method|approach|model|architect|result|experiment|analysis|conclus|discussion|limitation|"
    r"finding|observation|ablation|evaluation|design|implementation|training",
    re.I,
)
SECTION_BUDGET = 900


def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_html(arxiv_id):
    for url in (f"https://arxiv.org/html/{arxiv_id}", f"https://arxiv.org/abs/{arxiv_id}"):
        try:
            raw = http_get(url)
        except Exception:
            continue
        if b"<html" not in raw[:2000].lower():
            continue
        return url, raw.decode("utf-8", "replace")
    return None, None


def fetch_pdf_text(arxiv_id):
    try:
        raw = http_get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=120)
    except Exception as exc:  # noqa: BLE001
        print(f"  PDF failed {arxiv_id}: {exc}")
        return None
    try:
        out = subprocess.run(
            ["pdftotext", "-", "-"], input=raw, capture_output=True, check=False
        )
        return out.stdout.decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        print(f"  pdftotext failed {arxiv_id}: {exc}")
        return None


def html_to_digest(arxiv_id, html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.find("h1")
    title = " ".join(title.get_text(" ").split()) if title else arxiv_id
    abstract = ""
    ab = soup.find(class_=re.compile("abstract", re.I)) or soup.find("blockquote")
    if ab:
        abstract = " ".join(ab.get_text(" ").split())
    parts = [f"# {title}\n", f"ID: {arxiv_id}\n", f"## Abstract\n{abstract[:1800]}\n"]
    sections = soup.find_all("section")
    if not sections:
        body = soup.find("article") or soup
        text = " ".join(body.get_text(" ").split())
        parts.append("## Body (truncated)\n" + text[:12000])
        return "\n".join(parts), text
    full = []
    for sec in sections:
        h = sec.find(["h2", "h3", "h4"])
        name = " ".join(h.get_text(" ").split()) if h else ""
        txt = " ".join(sec.get_text(" ").split())
        full.append(f"\n## {name}\n{txt}")
        if name and KEEP.search(name):
            parts.append(f"\n## {name}\n{txt[:SECTION_BUDGET]}")
    return "\n".join(parts), "\n".join(full)


def process(arxiv_id, meta):
    os.makedirs(TEXT, exist_ok=True)
    os.makedirs(DIGEST, exist_ok=True)
    out_digest = os.path.join(DIGEST, f"{arxiv_id}.md")
    if os.path.exists(out_digest):
        return "skip"
    url, html = fetch_html(arxiv_id)
    if html:
        digest, full = html_to_digest(arxiv_id, html)
        source = "html"
    else:
        full = fetch_pdf_text(arxiv_id)
        if not full:
            return "fail"
        head = f"# {meta.get('title', arxiv_id)}\nID: {arxiv_id}\n## Abstract\n{meta.get('abstract', '')[:1800]}\n"
        digest = head + "\n## Body (first 14000 chars of PDF text)\n" + " ".join(full.split())[:14000]
        source = "pdf"
    with open(os.path.join(TEXT, f"{arxiv_id}.txt"), "w") as fh:
        fh.write(full)
    with open(out_digest, "w") as fh:
        fh.write(digest)
    print(f"  {arxiv_id}: {source} ({len(full)} chars)")
    return "ok"


def main():
    with open(os.path.join(DATA, "papers.json")) as fh:
        meta = {p["id"]: p for p in json.load(fh)}
    args = sys.argv[1:]
    ids = []
    if args and args[0] == "--from-triage":
        n = int(args[1])
        with open(os.path.join(DATA, "triage.json")) as fh:
            ranked = json.load(fh)
        ids = [r["id"] for r in ranked[:n]]
    else:
        ids = args
    counts = {"ok": 0, "skip": 0, "fail": 0}
    for i, aid in enumerate(ids):
        base = aid.split("v")[0]
        status = process(base, meta.get(base, {}))
        counts[status] += 1
        time.sleep(1.5)
    print(f"done: {counts}")


if __name__ == "__main__":
    main()
