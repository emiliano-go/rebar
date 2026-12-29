#!/usr/bin/env python3
"""Prove two structural defects in the grounded QA graph.

1. choose.features merges adjacent read windows into one reader text; the
   reader truncates at 384 tokens, silently cutting candidate sentences in the
   tail and assigning them the default reader margin.
2. The stage harness bypasses production structure routes.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import choose, engine, structure  # noqa: E402
from organ.grounded.quote import spans  # noqa: E402

BIBLE = Path("/data/agent-work/tmp/bible_limits/docs/baseline/bible.md")
ROWS = Path("/data/agent-work/bigloop-eval/bible/v8_run/stages.jsonl")
READER_MAX = 384
WINDOW = choose.WINDOW
READ = choose.READ


def _docs(row):
    docs = []
    for text in row.get("passages") or []:
        body = text.split("\n", 1)[1] if text.startswith("###") and "\n" in text else text
        if body.strip():
            docs.append(body)
    return docs


def _regions(pool, read):
    regions = []
    for i in sorted(read):
        j = i
        while j > 0 and i - j < WINDOW and pool[j - 1].src == pool[i].src:
            j -= 1
        k = i
        while k + 1 < len(pool) and k - i < WINDOW and pool[k + 1].src == pool[i].src:
            k += 1
        if regions and pool[regions[-1][0]].src == pool[i].src and j <= regions[-1][1] + 1:
            regions[-1][1] = max(regions[-1][1], k)
        else:
            regions.append([j, k])
    return regions


def _has_gold(text, gold):
    low = text.lower()
    return any(str(g).lower() in low for g in gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/truncation_proof.json"))
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    reader, ranker, verifier = engine._models()
    raw_tok = Tokenizer.from_file(str(ROOT / "models" / "rust" / "reader" / "tokenizer.json"))
    raw_tok.no_truncation()
    c = collections.Counter()
    examples = collections.defaultdict(list)
    for row in rows:
        q = row["q"]
        docs = _docs(row)
        pool = spans(docs)
        sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
        gold = [str(g) for g in (row.get("gold") or [])]
        if not sentences:
            continue
        ranked = dict(zip(range(len(sentences)), (float(x) for x in ranker(q, sentences))))
        read = sorted(range(len(sentences)), key=lambda i: -ranked[i])[:READ]
        regions = _regions(pool, read)
        c["regions_total"] += len(regions)
        truncated_regions = []
        for a, b in regions:
            text = docs[pool[a].src][pool[a].start:pool[b].start + pool[b].length]
            enc = raw_tok.encode(q, text)
            n = len(enc.ids)
            if n > READER_MAX:
                c["regions_truncated"] += 1
                last = min(READER_MAX, n) - 1
                while last >= 0 and enc.sequence_ids[last] != 1:
                    last -= 1
                cutoff = enc.offsets[last][1] if last >= 0 else 0
                truncated_regions.append((a, b, cutoff, n))
                examples["truncated_region"].append({
                    "q": q, "tokens": n, "cutoff_chars": cutoff, "region_chars": len(text),
                    "candidate_indices": [i for i in read if a <= i <= b],
                    "truncated_candidate_indices": [
                        i for i in read if a <= i <= b and (
                            pool[i].start - pool[a].start >= cutoff or pool[i].start + pool[i].length - pool[a].start > cutoff)
                    ],
                })
                for i in read:
                    if a <= i <= b:
                        c["read_candidates_in_truncated_region"] += 1
                        if pool[i].start - pool[a].start >= cutoff:
                            c["read_candidates_after_cutoff"] += 1
        gold_idx = [i for i, s in enumerate(sentences) if _has_gold(s, gold)]
        if row["verdict"] == "right":
            c["right"] += 1
            continue
        if not gold_idx:
            c[f"{row['verdict']}_no_pool_gold"] += 1
            continue
        c[f"{row['verdict']}_pool_gold"] += 1
        read_gold = [i for i in gold_idx if i in set(read)]
        if not read_gold:
            c[f"{row['verdict']}_gold_not_read"] += 1
            continue
        c[f"{row['verdict']}_gold_read"] += 1
        any_trunc = False
        for i in read_gold:
            for a, b, cutoff, n in truncated_regions:
                if a <= i <= b and pool[i].start - pool[a].start >= cutoff:
                    any_trunc = True
                    c[f"{row['verdict']}_gold_after_cutoff"] += 1
                    ans = reader.answer(q, [sentences[i]], emit_best=True)[0]
                    examples[f"{row['verdict']}_gold_after_cutoff"].append({
                        "q": q, "gold_span": gold, "old_margin": -0.5,
                        "single_sentence_margin": None if ans is None else round(ans.margin, 4),
                        "sentence": sentences[i][:220],
                    })
        if any_trunc:
            c[f"{row['verdict']}_rows_with_gold_after_cutoff"] += 1
    # Structure-route proof on stage structure failures.
    doc = BIBLE.read_text(encoding="utf-8") if BIBLE.exists() else ""
    ctx = {"doc": doc}
    struct_questions = []
    for row in rows:
        if row["verdict"] == "declined":
            low = row["q"].lower()
            if any(w in low for w in ("book", "chapter", "verse", "testament", "bible")):
                struct_questions.append(row["q"])
    prod = collections.Counter()
    for q in struct_questions:
        sq = None
        try:
            from organ.consumer import structured_qa
            sq = structured_qa.answer(q, ctx)
        except Exception as exc:
            sq = ("error", str(exc), None)
        gen = structure.answer_documents(q, doc, "bible.md") if doc else None
        if sq and sq[0] == "answer":
            prod["structured_qa_answer"] += 1
            examples["structure_route"].append({"q": q, "route": "structured_qa", "value": str(sq[1])[:180]})
        elif gen and gen.get("status") == "done":
            prod["generic_structure_answer"] += 1
            examples["structure_route"].append({"q": q, "route": "structure", "value": gen["value"][:180]})
        else:
            prod["still_unanswered"] += 1
            examples["structure_route"].append({"q": q, "route": "none",
                                                "sq": None if sq is None else str(sq[:2])[:180]})
    out = {
        "counts": dict(c),
        "structure_failures": len(struct_questions),
        "structure_production": dict(prod),
        "examples": examples,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("counts", "structure_failures", "structure_production")}, indent=2))
    print("examples saved:", args.out)


if __name__ == "__main__":
    main()
