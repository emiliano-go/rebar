#!/usr/bin/env python3
"""Convert accepted Dory section rows into looped-composer SFT prompt/target rows."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.answer_packet import AnswerPacket, section_packet, serialize_prompt  # noqa: E402


def make_prompt(row):
    base = AnswerPacket(organ="document", question=row.get("question", ""), answer="",
                        kind="section", grounded=True, style="explain",
                        length="long", format="explain")
    pkt = section_packet(base, row.get("section_topic", ""), row.get("evidence") or [],
                         row.get("sources") or [], state=row.get("state", ""),
                         word_limit=int(row.get("word_limit") or 0))
    return serialize_prompt(pkt), pkt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/long_doc_sections/train.jsonl")
    ap.add_argument("--train", default="data/long_doc_sections/sft_train.jsonl")
    ap.add_argument("--val", default="data/long_doc_sections/sft_val.jsonl")
    ap.add_argument("--val-frac", type=float, default=0.1)
    args = ap.parse_args()
    rows = []
    for line in (ROOT / args.inp).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("target"):
            continue
        prompt, pkt = make_prompt(r)
        rows.append({
            "id": r.get("id"), "prompt": prompt, "target": r["target"],
            "doc": r.get("doc"), "question": r.get("question"),
            "section_topic": r.get("section_topic"), "words": len(r["target"].split()),
            "ngram_overlap": r.get("ngram_overlap", 0.0),
            "evidence": r.get("evidence") or [], "sources": r.get("sources") or [],
            "state": r.get("state") or "", "word_limit": int(r.get("word_limit") or 0),
        })
    tr, va = [], []
    for r in rows:
        h = int(hashlib.sha1(str(r["id"]).encode()).hexdigest(), 16) % 10000
        (va if h < int(args.val_frac * 10000) else tr).append(r)
    for path, data in ((args.train, tr), (args.val, va)):
        p = ROOT / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(x) + "\n" for x in data), encoding="utf-8")
    def stats(data):
        if not data:
            return {}
        ws = [d["words"] for d in data]
        ov = [d["ngram_overlap"] for d in data]
        return {"n": len(data), "avg_words": round(sum(ws) / len(ws), 1),
                "avg_overlap": round(sum(ov) / len(ov), 3),
                "max_overlap": round(max(ov), 3)}
    print(json.dumps({"total": len(rows), "train": stats(tr), "val": stats(va)}, indent=2))


if __name__ == "__main__":
    main()
