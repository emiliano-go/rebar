#!/usr/bin/env python3
"""Trace saved grounded-QA failures through retrieval, spans, features, gate, and selection.

Reads a stages.jsonl snapshot (q, gold, verdict, passages, retrieval ranks) and
uses production models/default v3 artifact. No policy tuning is performed here.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import choose, engine, neural  # noqa: E402
from organ.grounded import span as span_mod  # noqa: E402
from organ.grounded.policy import load_policy  # noqa: E402
from organ.grounded.quote import spans  # noqa: E402

UNITS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
TENS = dict(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(),
    range(20, 100, 10)))


def numbers(text: str) -> str:
    out, total, group, inside = [], 0, 0, False
    normalized = text.lower().replace("thrice", "three").replace("twice", "two")
    for word in re.findall(r"[a-z]+|\d+", normalized):
        if word in UNITS or word in TENS:
            group += UNITS.get(word, TENS.get(word, 0))
            inside = True
        elif word == "hundred" and inside:
            group *= 100
        elif word == "thousand" and inside:
            total, group = total + group * 1000, 0
        elif word == "and" and inside:
            continue
        elif inside:
            out.append(str(total + group))
            total, group, inside = 0, 0, False
    if inside:
        out.append(str(total + group))
    return text.lower() + " " + " ".join(out)


def has(text: str, gold) -> bool:
    seen = numbers(text)
    return any(re.search(r"\b%s" % re.escape(str(g).lower()), seen) for g in gold)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def body_docs(passages) -> list[str]:
    out = []
    for text in passages:
        body = text.split("\n", 1)[1] if text.startswith("###") and "\n" in text else text
        if body.strip():
            out.append(body)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=Path,
                    default=Path("/data/agent-work/grounded_training/v12_partial_snapshot.jsonl"))
    ap.add_argument("--out", type=Path,
                    default=Path("/data/agent-work/grounded_training/v12_failure_trace.jsonl"))
    ap.add_argument("--summary", type=Path,
                    default=Path("/data/agent-work/grounded_training/v12_failure_summary.json"))
    args = ap.parse_args()

    policy = load_policy()
    weights = policy["weights"]
    threshold = float(policy["threshold"])
    reader, ranker, verifier = engine._models()
    rows = [json.loads(line) for line in args.stages.read_text().splitlines() if line.strip()]
    failures = [row for row in rows if row["verdict"] != "right"]
    counts = collections.Counter()
    reasons = collections.Counter()
    records = []

    for row_index, row in enumerate(failures):
        question = row["q"]
        gold = row["gold"]
        docs = body_docs(row["passages"])
        pool = spans(docs)
        feats, detail = choose.features(
            question, docs, pool, reader, ranker, verifier, return_detail=True)
        sentences = detail["sentences"]
        scored = sorted(
            ((choose.probability(f, weights), i) for i, f in enumerate(feats)),
            key=lambda pair: -pair[0])
        best_p, best_i = scored[0] if scored else (0.0, None)
        gold_idx = [i for i, s in enumerate(sentences) if has(s, gold)]
        gold_scores = sorted(((choose.probability(feats[i], weights), i) for i in gold_idx),
                             key=lambda pair: -pair[0])
        rank_order = sorted(range(len(sentences)),
                            key=lambda i: -detail["ranked"].get(i, -1e9))
        selected, info = choose.select_candidates(
            question, feats, sentences, policy, verifier=verifier,
            compat=lambda q, s: span_mod.sentence_score(q, s))
        top_gold = gold_scores[0] if gold_scores else None
        gold_ranker_rank = (rank_order.index(top_gold[1]) if top_gold else None)
        read_set = set(detail["read"])
        gold_in_read = (top_gold[1] in read_set) if top_gold else None
        selected_gold = [i for i in selected if i in set(gold_idx)]
        selected_contains_gold = bool(selected_gold)
        top_gold_p = top_gold[0] if top_gold else None
        retrieval_gold = row.get("used_rank") is not None
        has_span = bool(gold_idx)

        if row["verdict"] == "wrong":
            reason = "selected_wrong_over_gold" if top_gold else "selected_wrong_no_gold_span"
            if top_gold_p is not None and top_gold_p >= threshold and not selected_contains_gold:
                reason = "selected_wrong_conflict_or_rank"
        else:
            if not retrieval_gold:
                reason = "retrieval_miss"
            elif not has_span:
                reason = "span_missing_gold"
            elif top_gold_p is not None and top_gold_p >= threshold:
                reason = "gold_above_gate_but_declined"
            elif best_p >= threshold:
                reason = "top_above_gate_but_declined"
            else:
                reason = "gate_below_threshold"
        reasons[reason] += 1
        counts[f"{row['verdict']}:{reason}"] += 1

        def pack_feature(i):
            if i is None:
                return None
            f = feats[i]
            return {
                "index": i,
                "probability": round(choose.probability(f, weights), 6),
                "features": [round(float(x), 4) for x in f],
                "contributions": {
                    name: round(float(w * x), 4)
                    for name, w, x in zip(policy["features"], weights, f)
                },
                "sentence": sentences[i][:500],
                "gold_sentence": i in set(gold_idx),
            }

        rec = {
            "row_index": row_index,
            "q": question,
            "verdict": row["verdict"],
            "gold": gold,
            "retrieval": {
                "words_rank": row.get("words_rank"),
                "meaning_rank": row.get("meaning_rank"),
                "used_rank": row.get("used_rank"),
                "passages": len(row.get("passages", [])),
                "gold_in_passages": retrieval_gold,
            },
            "span": {
                "n_sentences": len(sentences),
                "gold_sentence_indices": gold_idx,
                "gold_sentence_count": len(gold_idx),
                "gold_ranker_rank": gold_ranker_rank,
                "gold_in_read": gold_in_read,
            },
            "question": {
                "kind": neural.question_kind(question),
                "types": neural._question_types(question),
            },
            "policy": {
                "threshold": threshold,
                "decision": info.get("decision"),
                "conflict_score": info.get("conflict_score"),
                "gap": info.get("gap"),
                "probability_candidates": info.get("probability_candidates"),
                "selected": selected,
                "selected_probabilities": [
                    round(choose.probability(feats[i], weights), 6) for i in selected],
                "selected_contains_gold": selected_contains_gold,
                "selected_top": pack_feature(best_i),
                "best_gold": pack_feature(top_gold[1] if top_gold else None),
                "top_gold_probability": (round(top_gold_p, 6) if top_gold_p is not None else None),
                "all_gold_probabilities": [
                    round(p, 6) for p, _ in gold_scores[:5]],
                "gate_pass_indices": [i for p, i in scored if p >= threshold][:10],
                "gate_pass_count": sum(1 for p, _ in scored if p >= threshold),
                "gold_gate_pass": top_gold_p is not None and top_gold_p >= threshold,
                "best_probability": round(best_p, 6),
                "best_gold_compat": None,
                "best_top_compat": None,
            },
            "cause": reason,
        }
        if row["verdict"] == "wrong":
            rec["selection_over_gold"] = {
                "selected_indices": selected,
                "gold_best_index": top_gold[1] if top_gold else None,
                "gold_best_probability": (round(top_gold_p, 6) if top_gold_p is not None else None),
            }
        records.append(rec)
        print(f"{row['verdict']:8} {reason:32} {question[:65]}", flush=True)

    gate_declines = [r for r in records if r["cause"] == "gate_below_threshold"]
    retrieval_misses = [r for r in records if r["cause"] == "retrieval_miss"]
    wrong_records = [r for r in records if r["verdict"] == "wrong"]
    gate_summary = {
        "n": len(gate_declines),
        "gold_wanted_1": sum(1 for r in gate_declines
                             if (r["policy"]["best_gold"] or {}).get("features", [0]*5)[2] >= 1),
        "gold_wanted_positive": sum(1 for r in gate_declines
                                    if (r["policy"]["best_gold"] or {}).get("features", [0]*5)[2] > 0),
        "gold_reader_positive": sum(1 for r in gate_declines
                                    if (r["policy"]["best_gold"] or {}).get("features", [0]*5)[0] > 0),
        "gold_ranker_positive": sum(1 for r in gate_declines
                                    if (r["policy"]["best_gold"] or {}).get("features", [0]*5)[1] > 0),
        "gold_verifier_positive": sum(1 for r in gate_declines
                                      if (r["policy"]["best_gold"] or {}).get("features", [0]*5)[4] > 0),
        "gold_all_nonbias_positive": sum(
            1 for r in gate_declines
            if all((r["policy"]["best_gold"] or {}).get("features", [0]*5)[k] > 0
                   for k in (0, 1, 2, 4))),
        "gold_top_by_ranker": sum(1 for r in gate_declines
                                  if r["span"]["gold_ranker_rank"] == 0),
        "gold_in_read": sum(1 for r in gate_declines if r["span"]["gold_in_read"]),
        "gold_reader_default": sum(
            1 for r in gate_declines
            if (r["policy"]["best_gold"] or {}).get("features", [0]*5)[0] == -0.5),
    }
    retr_summary = {
        "n": len(retrieval_misses),
        "words_and_meaning_miss": sum(1 for r in retrieval_misses
                                      if r["retrieval"]["words_rank"] is None
                                      and r["retrieval"]["meaning_rank"] is None),
        "words_miss_only": sum(1 for r in retrieval_misses
                               if r["retrieval"]["words_rank"] is None
                               and r["retrieval"]["meaning_rank"] is not None),
        "meaning_miss_only": sum(1 for r in retrieval_misses
                                 if r["retrieval"]["words_rank"] is not None
                                 and r["retrieval"]["meaning_rank"] is None),
        "both_hit_but_used_miss": sum(1 for r in retrieval_misses
                                      if r["retrieval"]["words_rank"] is not None
                                      and r["retrieval"]["meaning_rank"] is not None),
    }
    for r in gate_declines:
        bg = r["policy"]["best_gold"]
        if bg is not None:
            r["gate_features"] = bg["features"]
            r["gate_contributions"] = bg["contributions"]
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    summary = {
        "n_rows": len(rows),
        "n_failures": len(failures),
        "verdicts_all": dict(collections.Counter(r["verdict"] for r in rows)),
        "failure_reasons": dict(reasons),
        "by_verdict_reason": dict(counts),
        "question_kinds": dict(collections.Counter(r["question"]["kind"] for r in records)),
        "n_retrieval_gold": sum(1 for r in records if r["retrieval"]["gold_in_passages"]),
        "n_gold_span": sum(1 for r in records if r["span"]["gold_sentence_count"]),
        "n_gold_gate_pass": sum(1 for r in records if r["policy"]["gold_gate_pass"]),
        "n_best_gate_pass": sum(1 for r in records if r["policy"]["best_probability"] >= threshold),
        "decisions": dict(collections.Counter(str(r["policy"]["decision"]) for r in records)),
        "gate_declines": gate_summary,
        "retrieval_miss_summary": retr_summary,
        "retrieval_misses": [
            {"q": r["q"], "words_rank": r["retrieval"]["words_rank"],
             "meaning_rank": r["retrieval"]["meaning_rank"], "verdict": r["verdict"]}
            for r in retrieval_misses
        ],
        "wrongs": [
            {"q": r["q"], "cause": r["cause"],
             "selected_probability": r["policy"]["selected_top"]["probability"] if r["policy"]["selected_top"] else None,
             "gold_probability": r["policy"]["top_gold_probability"],
             "gold_in_span_pool": r["span"]["gold_sentence_count"] > 0,
             "decision": r["policy"]["decision"]}
            for r in wrong_records
        ],
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
