#!/usr/bin/env python3
"""P0 pilot: build section packets for 15-20 docs and render with the composer.

This is the hierarchical shell only: a deterministic heading/paragraph splitter,
one packet per section (no short answer), the 60M looped writer via the central
AnswerComposer, and final HTML superscript links.  P1 replaces the splitter
with the real chunker/retriever/outline/router; P2 replaces the writer targets.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.answer_head import compose  # noqa: E402
from organ.answer_packet import AnswerPacket, section_packet  # noqa: E402


def sections(text: str, max_sections: int = 5):
    parts = re.split(r"(?m)^(#{1,3})\s+(.+?)\s*$", text)
    blocks = []
    if len(parts) > 1:
        pre = parts[0].strip()
        if len(pre.split()) >= 40:
            blocks.append(("Overview", pre))
        for i in range(1, len(parts) - 1, 3):
            heading = parts[i + 1].strip()
            body = parts[i + 2].strip()
            if len(body.split()) >= 30:
                blocks.append((heading, body))
    if not blocks:
        words = text.split()
        for i in range(0, len(words), 120):
            body = " ".join(words[i:i + 300])
            if len(body.split()) >= 30:
                blocks.append(("Section %d" % (len(blocks) + 1), body))
    return blocks[:max_sections]


def chunks(text: str, target_words: int = 120, limit: int = 3):
    words = text.split()
    out = []
    for i in range(0, len(words), target_words):
        chunk = " ".join(words[i:i + target_words])
        if chunk.strip():
            out.append(chunk)
        if len(out) >= limit:
            break
    return out


def build_packet(rel: str, question: str, heading: str, body: str, state: str):
    base = AnswerPacket(organ="document", question=question, answer="",
                        kind="section", grounded=True, style="explain",
                        length="long", format="explain")
    ev, src = [], []
    for i, chunk in enumerate(chunks(body), 1):
        title = "%s § %s" % (rel, heading)
        ev.append({"text": chunk, "citation": "S%d" % i,
                   "title": title, "url": ""})
        src.append({"index": i, "title": title, "url": ""})
    return section_packet(base, heading, ev, src, state=state,
                          word_limit=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-glob", default="docs/**/*.md")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", default="bench/long_doc_p0_pilot.json")
    args = ap.parse_args()
    paths = sorted(glob.glob(str(ROOT / args.docs_glob), recursive=True))[:args.limit]
    records = []
    for path in paths:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            continue
        rel = str(p.relative_to(ROOT))
        blocks = sections(text)
        if not blocks:
            continue
        question = "What are the key points of %s?" % rel
        outline = [b[0] for b in blocks]
        state = "Outline: " + " | ".join(outline)
        for heading, body in blocks:
            packet = build_packet(rel, question, heading, body, state)
            out = compose(packet, backend="looped")
            records.append({
                "doc": rel,
                "section": heading,
                "source": out.source,
                "fallback_reason": out.fallback_reason,
                "words": len(out.prose.split()),
                "paragraphs": len([x for x in out.prose.split("\n\n") if x.strip()]),
                "has_internal_marker": bool(re.search(r"\[S\d+\]", out.prose)),
                "has_html_link": '<sup><a href="#src-' in out.prose,
                "has_quote": '"' in out.prose,
                "has_sources_anchor": '<a id="src-' in out.prose,
                "prose_preview": out.prose[:220],
            })
    accepted = sum(1 for r in records if r["source"] == "looped")
    summary = {
        "docs": len({r["doc"] for r in records}),
        "sections": len(records),
        "looped_accepted": accepted,
        "card_fallback": len(records) - accepted,
        "internal_markers": sum(1 for r in records if r["has_internal_marker"]),
        "quoted_outputs": sum(1 for r in records if r["has_quote"]),
        "with_html_link": sum(1 for r in records if r["has_html_link"]),
        "with_sources_anchor": sum(1 for r in records if r["has_sources_anchor"]),
        "avg_words": round(sum(r["words"] for r in records) / max(1, len(records)), 1),
        "unique_section_openings": len({
            " ".join(r["prose_preview"].split()[2:8]) for r in records}),
    }
    out = {"summary": summary, "sections": records}
    (ROOT / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
