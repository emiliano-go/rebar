#!/usr/bin/env python3
"""Evaluate compatibility + span extraction on open held-out domains."""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import compat, neural, span  # noqa: E402


def segments(context: str):
    out = []
    start = 0
    for i, ch in enumerate(context):
        if ch in ".!?":
            nxt = context[i + 1] if i + 1 < len(context) else " "
            if nxt.isspace() or i + 1 == len(context):
                s, e = start, i + 1
                while s < e and not context[s].isalnum():
                    s += 1
                while e > s and not context[e - 1].isalnum() and context[e - 1] not in ".!?":
                    e -= 1
                if e > s:
                    out.append((context[s:e], s, e))
                start = i + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/data/agent-work/grounded_training/open_data_v2.jsonl"))
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/open_eval.json"))
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("split") == args.split and r.get("gold_spans")]
    rng = random.Random(7)
    per = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        domain = r.get("domain") or "unknown"
        q = r.get("question") or ""
        segs = segments(r.get("context") or "")
        gold = r["gold_spans"][0]
        gtext = gold.get("text") or ""
        gold_sent = ""
        for text, s, e in segs:
            if s <= gold["start"] and gold["end"] <= e:
                gold_sent = text
                break
        if not gold_sent:
            per[domain]["no_sentence"] += 1
            continue
        per[domain]["n"] += 1
        # Sentence selection against another sentence from the same context.
        others = [t for t, _s, _e in segs if t != gold_sent]
        if others:
            neg = rng.choice(others)
            pg = compat.probability(q, gold_sent, "") or 0.0
            pn = compat.probability(q, neg, "") or 0.0
            per[domain]["pos_p_sum"] += pg
            per[domain]["neg_p_sum"] += pn
            per[domain]["sentence_ranked"] += int(pg > pn)
            per[domain]["sentence_thresh"] += int(pg >= 0.5)
        chosen, score = span.best_span(q, gold_sent)
        if chosen:
            per[domain]["span_selected"] += 1
            gl, cl = gtext.lower(), chosen.lower()
            if gl in cl or cl in gl:
                per[domain]["span_contains_gold"] += 1
            if gl == cl:
                per[domain]["span_exact"] += 1
        else:
            per[domain]["span_none"] += 1
            if gtext.lower() in gold_sent.lower():
                per[domain]["gold_sentence_contains_gold"] += 1
    summary = {}
    for domain, c in sorted(per.items()):
        n = c["n"] or 1
        summary[domain] = {
            "n": c["n"],
            "sentence_ranked": round(c["sentence_ranked"] / max(1, c["n"]), 4),
            "sentence_thresh": round(c["sentence_thresh"] / max(1, c["n"]), 4),
            "mean_pos": round(c["pos_p_sum"] / max(1, c["n"]), 4),
            "mean_neg": round(c["neg_p_sum"] / max(1, c["n"]), 4),
            "span_selected": round(c["span_selected"] / n, 4),
            "span_contains_gold": round(c["span_contains_gold"] / n, 4),
            "span_exact": round(c["span_exact"] / n, 4),
            "gold_sentence_contains_gold": round(c["gold_sentence_contains_gold"] / n, 4),
            "no_sentence": c["no_sentence"],
        }
    out = {"split": args.split, "model": compat.available(), "domains": summary}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
