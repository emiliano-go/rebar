#!/usr/bin/env python3
"""Fetch full text for selected papers and write focused section digests.

HTML first (arXiv LaTeXML), PDF fallback with pdftotext. CPU only, stdlib+bs4.
"""
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

OUT = Path("/data/agent-work/wt-super-memory/research/prototypes/super-memory/deep")
OUT.mkdir(parents=True, exist_ok=True)

IDS = """2611.15729v1 2609.32049v1 2612.04831v1 2606.22030v2 2605.20926v1 2608.19652v2
2606.27472v1 2610.09348v1 2609.36457v2 2611.29004v1 2610.41521v1 2610.07309v1
2611.41382v1 2605.30771v1 2607.27773v2 2601.02845v2 2604.07877v2 2604.27695v2
2606.04555v1 2612.14626v1 2609.07093v2 2609.23466v4 2610.05343v1 2605.03675v3
2606.17328v1 2607.00017v2 2611.10683v1 2609.30289v1 2604.22085v1 2606.06054v1
2610.02472v1 2606.09483v1 2604.04853v1 2608.03463v1 2606.10694v1 2611.07631v1
2608.13921v1 2610.22209v1""".split()

PRIORITY = [
    ("method", 1), ("approach", 1), ("architecture", 1), ("model", 1), ("design", 1),
    ("result", 2), ("experiment", 2), ("evaluation", 2), ("analysis", 2),
    ("introduction", 3), ("conclusion", 3), ("limitation", 3), ("discussion", 3),
]
SKIP = ("related work", "background", "appendix", "references", "acknowledg", "ethic", "reproduc")


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "rebar-research-scan/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def clean(text):
    text = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", text)  # citations
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def html_sections(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    article = soup.find("article") or soup.find("main") or soup
    out = []
    # abstract first
    abstract = article.find(class_=re.compile("ltx_abstract"))
    if abstract:
        out.append(("abstract", clean(abstract.get_text(" "))))
    for sec in article.find_all("section"):
        h = sec.find(["h1", "h2", "h3", "h4"])
        heading = clean(h.get_text(" ")).lower() if h else ""
        if not heading or any(s in heading for s in SKIP):
            continue
        # section text without nested sections (they are visited separately)
        parts = []
        for child in sec.children:
            if getattr(child, "name", None) == "section":
                continue
            if getattr(child, "name", None) in ("p", "ul", "ol", "div", "table", "figure"):
                txt = clean(child.get_text(" "))
                if txt:
                    parts.append(txt)
        body = " ".join(parts)
        if len(body.split()) > 30:
            out.append((heading, body))
    return out


def pdf_sections(pdf):
    txt = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True, check=True).stdout.decode("utf-8", "ignore")
    lines = txt.splitlines()
    secs, cur, buf = [], "front", []
    for line in lines:
        s = line.strip()
        if 3 <= len(s) <= 90 and re.match(r"^(\d+(\.\d+)*\.?\s+)?[A-Z][A-Za-z0-9 ,:\-]+$", s) and not s.endswith("."):
            low = s.lower()
            if any(k in low for k in ("introduction", "method", "approach", "architecture", "model", "experiment", "result", "evaluation", "analysis", "conclusion", "limitation", "discussion", "related work", "background")):
                secs.append((cur, " ".join(buf)))
                cur, buf = low, []
                continue
        buf.append(s)
    secs.append((cur, " ".join(buf)))
    return [(h, clean(b)) for h, b in secs if b]


def score_heading(h):
    for key, pri in PRIORITY:
        if key in h:
            return pri
    return 9


def digest(sections, budget=1500):
    chosen, used = [], set()
    for pri in (1, 2, 3):
        for i, (h, body) in enumerate(sections):
            if i in used or score_heading(h) != pri:
                continue
            remaining = budget - sum(len(b.split()) for _, b in chosen)
            if remaining <= 100:
                break
            words = body.split()
            chosen.append((h, " ".join(words[:remaining])))
            used.add(i)
    return chosen


def main():
    for aid in IDS:
        target = OUT / f"{aid.split('v')[0]}.txt"
        if target.exists() and target.stat().st_size > 500:
            print(f"{aid}: cached", file=sys.stderr)
            continue
        sections = None
        try:
            html = get(f"https://arxiv.org/html/{aid}")
            sections = html_sections(html)
        except Exception as exc:
            print(f"{aid}: html failed ({exc}); pdf fallback", file=sys.stderr)
        if not sections:
            try:
                pdf = get(f"https://arxiv.org/pdf/{aid}")
                sections = pdf_sections(pdf)
            except Exception as exc:
                print(f"{aid}: PDF FAILED ({exc})", file=sys.stderr)
                continue
        chosen = digest(sections)
        text = "\n\n".join(f"## {h}\n{b}" for h, b in chosen)
        target.write_text(f"# {aid}\n\n{text}\n")
        print(f"{aid}: {len(text.split())} words from {len(sections)} sections", file=sys.stderr)
        time.sleep(2.0)


if __name__ == "__main__":
    main()
