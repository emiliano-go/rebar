#!/usr/bin/env python3
"""Build SQuAD2-style extractor training data from open MuSiQue chains.

Each example is (hop subquestion, context sentence, answer span) with a
balanced NONE class (1 positive + 1 negative context per hop):
- positive: a sentence (or 2-sentence window) from the supporting
  paragraph that contains the hop's gold answer at char offsets
- negative: a sentence from the chain without the gold answer (sibling
  sentence or distractor paragraph)
No BFCL text is read.  Chains from the query-rewriter validation file are
kept out of training and used as the extractor validation set.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
from build_query_rewriter_data import hop_query  # noqa: E402


def sentences(text: str):
    out = []
    for s in re.split(r"(?<=[.!?])\s+", str(text or "").strip()):
        s = s.strip()
        if len(s) >= 25:
            out.append(s)
    return out


def find_span(sentence: str, answer: str):
    """Char offsets of the answer in sentence (case-insensitive)."""
    if not answer:
        return None
    m = re.search(re.escape(answer), sentence, re.I)
    if m:
        return m.start(), m.end()
    # Allow punctuation/whitespace differences by token matching.
    a_toks = re.findall(r"[a-z0-9]+", answer.lower())
    if not a_toks:
        return None
    toks = [(m.group(0), m.start(), m.end())
            for m in re.finditer(r"[a-z0-9]+", sentence.lower())]
    for i in range(0, len(toks) - len(a_toks) + 1):
        if all(toks[i + k][0] == a_toks[k] for k in range(len(a_toks))):
            return toks[i][1], toks[i + len(a_toks) - 1][2]
    return None


def examples_for_hop(q: str, answer: str, paragraphs, rng):
    support_sents, sibling_sents, other_sents = [], [], []
    support_candidates = []
    for p in paragraphs:
        sents = sentences(p.get("paragraph_text"))
        if not sents:
            continue
        if p.get("is_supporting"):
            for s in sents:
                span = find_span(s, answer)
                if span and not (span[0] == 0 and False):
                    support_candidates.append((s, span))
                elif answer and re.search(
                        r"\b" + re.escape(answer) + r"\b", s, re.I):
                    support_candidates.append((s, (s.lower().find(
                        answer.lower()), len(answer))))
        hits = [s for s in sents
                if not answer or answer.lower() not in s.lower()]
        if p.get("is_supporting"):
            sibling_sents.extend(hits)
        else:
            other_sents.extend(hits)
    if not support_candidates:
        return []
    text, (st, en) = support_candidates[0]
    # A 2-sentence window gives the model a little context; span stays
    # anchored on the answer.
    out = [{"question": q, "context": text,
            "answers": [{"text": text[st:en], "start": st, "end": en}]}]
    neg_pool = sibling_sents + other_sents
    if neg_pool:
        neg = rng.choice(neg_pool)
        out.append({"question": q, "context": neg, "answers": []})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--val-chains",
                    default="data/open_plan/rewriter_train_val.jsonl")
    ap.add_argument("--out-train", default="data/open_plan/extractor_train.jsonl")
    ap.add_argument("--out-val", default="data/open_plan/extractor_val.jsonl")
    ap.add_argument("--limit-train", type=int, default=6000)
    ap.add_argument("--limit-val", type=int, default=400)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    val_chain_ids = {str(json.loads(l).get("row_id") or json.loads(l).get("chain_id")).rsplit(":", 1)[0]
                     for l in open(args.val_chains)}
    chains = [json.loads(l) for l in open(args.chains)]
    rng.shuffle(chains)
    train_chains = [c for c in chains if str(c["id"]) not in val_chain_ids]
    val_chains = [c for c in chains if str(c["id"]) in val_chain_ids]
    train_chains = train_chains[:args.limit_train]
    val_chains = val_chains[:args.limit_val]

    def build(rows, out_path):
        n_ex = 0
        n_match = 0
        with open(out_path, "w") as f:
            for c in rows:
                dec = c.get("question_decomposition") or []
                paras = c.get("paragraphs") or []
                answers = []
                ok = True
                for i, d in enumerate(dec):
                    a = str(d.get("answer") or "").strip()
                    if not a:
                        ok = False
                        break
                    answers.append(a)
                if not ok:
                    continue
                resolved = []
                for i, d in enumerate(dec):
                    q = hop_query(d, i, resolved)
                    q = re.sub(r"\s+", " ", q).strip()
                    gold = answers[i]
                    if q:
                        for ex in examples_for_hop(q, gold, paras, rng):
                            ex["chain_id"] = str(c["id"])
                            ex["hop"] = i
                            ex["gold"] = gold
                            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                            n_ex += 1
                            if ex["answers"]:
                                n_match += 1
                    resolved.append(gold)
        return n_ex, n_match

    tr = build(train_chains, args.out_train)
    va = build(val_chains, args.out_val)
    print("WROTE %s examples=%d pos=%d" % (args.out_train, *tr))
    print("WROTE %s examples=%d pos=%d" % (args.out_val, *va))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
