#!/usr/bin/env python3
"""Evaluate the looped composer on P2 section rows (SFT val)."""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.answer_head import compose  # noqa: E402
from organ.answer_packet import AnswerPacket, section_packet  # noqa: E402


def ngram_overlap(text, evidence, n=8):
    def grams(s):
        w = re.findall(r"[a-z0-9]+", s.lower())
        return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
    g = grams(text)
    if not g:
        return 0.0
    ref = grams(" ".join(str(ev.get("text") or "") for ev in evidence))
    return round(len(g & ref) / len(g), 3)


def word_f1(a, b):
    def toks(s):
        return re.findall(r"[a-z0-9]+", str(s or "").lower())
    x, y = toks(a), toks(b)
    if not x or not y:
        return 0.0
    from collections import Counter
    c = Counter(x) & Counter(y)
    same = sum(c.values())
    if not same:
        return 0.0
    p = same / len(x); r = same / len(y)
    return round(2 * p * r / (p + r), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="data/long_doc_sections/sft_val.jsonl")
    ap.add_argument("--out", default="bench/section_composer_val.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / args.val).read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    recs = []
    for r in rows:
        base = AnswerPacket(organ="document", question=r.get("question", ""), answer="",
                            kind="section", grounded=True, style="explain",
                            length="long", format="explain")
        pkt = section_packet(base, r.get("section_topic", ""), r.get("evidence") or [],
                             r.get("sources") or [], state=r.get("state", ""),
                             word_limit=int(r.get("word_limit") or 0))
        out = compose(pkt, backend="looped")
        recs.append({
            "id": r.get("id"), "source": out.source,
            "fallback_reason": out.fallback_reason,
            "words": len(out.prose.split()),
            "ngram_overlap": ngram_overlap(out.prose, pkt.evidence),
            "target_words": r.get("words", len(r.get("target", "").split())),
            "word_f1": word_f1(out.prose, r.get("target", "")),
            "has_internal": bool(re.search(r"\[S\d+\]", out.prose)),
            "has_quote": '"' in out.prose,
            "has_link": '<sup><a href="#src-' in out.prose,
            "has_anchor": '<a id="src-' in out.prose,
        })
    accepted = sum(1 for r in recs if r["source"] == "looped")
    summary = {
        "n": len(recs), "accepted": accepted,
        "fallback": len(recs) - accepted,
        "accept_rate": round(accepted / max(1, len(recs)), 3),
        "avg_words": round(sum(r["words"] for r in recs) / max(1, len(recs)), 1),
        "avg_ngram_overlap": round(sum(r["ngram_overlap"] for r in recs) / max(1, len(recs)), 3),
        "avg_word_f1": round(sum(r["word_f1"] for r in recs) / max(1, len(recs)), 3),
        "internal_markers": sum(1 for r in recs if r["has_internal"]),
        "quoted": sum(1 for r in recs if r["has_quote"]),
        "with_link": sum(1 for r in recs if r["has_link"]),
        "with_anchor": sum(1 for r in recs if r["has_anchor"]),
    }
    (ROOT / args.out).write_text(json.dumps({"summary": summary, "rows": recs}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
