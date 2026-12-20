#!/usr/bin/env python3
"""Rebuild tighter digests from saved full text (no network).

The saved data/text/<id>.txt already contains "## <section>" headings, so a
compact digest can be re-derived locally: abstract from papers.json plus the
first 500 chars of each matching section, capped at 4000 chars total.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
TEXT = os.path.join(DATA, "text")
DIGEST = os.path.join(DATA, "digest")
KEEP = re.compile(
    r"method|approach|model|architect|result|experiment|analysis|conclus|discussion|limitation|"
    r"finding|observation|ablation|evaluation|design|training|motivation|background",
    re.I,
)
PRIORITY = re.compile(r"method|approach|architect|result|experiment|analysis|conclus", re.I)
SECTION_BUDGET = 420
TOTAL_BUDGET = 2800


def main():
    with open(os.path.join(DATA, "papers.json")) as fh:
        meta = {p["id"]: p for p in json.load(fh)}
    os.makedirs(DIGEST, exist_ok=True)
    n = 0
    for fn in sorted(os.listdir(TEXT)):
        pid = fn[:-4]
        with open(os.path.join(TEXT, fn)) as fh:
            raw = fh.read()
        # split into (heading, body) chunks
        chunks = re.split(r"\n## ", raw)
        secs = []
        for ch in chunks[1:]:
            head, _, body = ch.partition("\n")
            secs.append((head.strip(), " ".join(body.split())))
        if not secs:
            continue
        # priority sections first, then the rest, while under budget
        ordered = sorted(secs, key=lambda s: (0 if PRIORITY.search(s[0]) else 1))
        parts = [f"# {meta.get(pid, {}).get('title', pid)}\nID: {pid}\n",
                 f"## Abstract\n{meta.get(pid, {}).get('abstract', '')[:900]}\n"]
        used = 0
        chosen = []
        for head, body in ordered:
            if not KEEP.search(head) or used >= TOTAL_BUDGET:
                continue
            piece = f"\n## {head}\n{body[:SECTION_BUDGET]}"
            chosen.append(piece)
            used += len(piece)
        parts.extend(chosen)
        with open(os.path.join(DIGEST, f"{pid}.md"), "w") as fh:
            fh.write("\n".join(parts))
        n += 1
    print(f"rebuilt {n} digests")


if __name__ == "__main__":
    main()
