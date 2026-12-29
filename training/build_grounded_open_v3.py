#!/usr/bin/env python3
"""Build repaired open-domain grounded data (v3).

Only permitted open data is used: existing open synthetic rows, open Dory rows,
and newly generated open-domain templates. No Bible/SQuAD/diagnostic input.
Rows carry structured fact keys, document IDs, template families, and explicit
cross-context negatives validated independently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import build_grounded_open_data as base  # noqa: E402
from organ.grounded import firewall  # noqa: E402
from organ.grounded.question import parse_question  # noqa: E402

OLD = Path("/data/agent-work/grounded_training/open_data_v2.jsonl")
OUT = Path("/data/agent-work/grounded_training/open_data_v3.jsonl")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _gold_text(row: dict) -> str:
    spans = row.get("gold_spans") or []
    return " ".join(str(s.get("text", "")) for s in spans).strip()


def _fact_key(question: str, gold: str, answer_type: str) -> str:
    plan = parse_question(question)
    anchors = "|".join(plan.constraints.required_anchors)
    return _digest(f"{question.lower().strip()}|{gold.lower().strip()}|{anchors}|{answer_type}")


def _family(domain: str, question: str) -> str:
    # Domain-qualified question shape; generated rows keep the same family only
    # inside one split because domains are assigned to exactly one split.
    skeleton = re.sub(r"\b\d[\d,.]*\b", "<num>", question.lower())
    skeleton = re.sub(r"[^a-z<>]+", " ", skeleton)
    words = [w for w in skeleton.split() if w not in {
        "what", "which", "who", "where", "when", "how", "many", "much", "the", "a", "an",
        "is", "are", "was", "were", "do", "does", "did", "of", "to", "in", "on", "for",
        "at", "by", "with", "and", "or", "from", "this", "that",
    }]
    return f"{domain}:{' '.join(words[:8])}"


def _prepare(row: dict, split: str, source: str) -> dict:
    question = str(row.get("question") or "")
    context = str(row.get("context") or "")
    gold = _gold_text(row)
    answer_type = str(row.get("answer_type") or "other")
    domain = str(row.get("domain") or "unknown")
    doc_id = f"{split}:{domain}:{_digest(context)}"
    plan = parse_question(question)
    fact_key = _fact_key(question, gold, answer_type) if gold else None
    out = {
        "question": question,
        "context": context,
        "gold_spans": row.get("gold_spans") or [],
        "answer_type": answer_type,
        "domain": domain,
        "split": split,
        "source": source,
        "document_id": doc_id,
        "template_family": _family(domain, question),
        "fact_key": fact_key,
        "required_fact": {
            "fact_key": fact_key,
            "anchors": list(plan.constraints.required_anchors),
            "predicate": plan.relation.predicate,
            "answer_type": answer_type,
            "gold": gold,
            "document_id": doc_id,
        },
        "context_fact_keys": [],
    }
    if not gold:
        out["negative"] = "existing_unanswerable"
    return out


def _pick(rows: list[dict], domain: str, limit: int,
          rng: random.Random) -> list[dict]:
    pool = [r for r in rows if r.get("domain") == domain]
    rng.shuffle(pool)
    return pool[:limit]


def _cross_context_negatives(rows: list[dict], split: str,
                             count: int, rng: random.Random) -> list[dict]:
    answerable = [r for r in rows if r["gold_spans"] and r["fact_key"]]
    if len(answerable) < 2:
        return []
    out = []
    used = set()
    for _ in range(count * 5):
        if len(out) >= count:
            break
        donor, donor2 = rng.sample(answerable, 2)
        target = donor2 if donor2["document_id"] != donor["document_id"] else None
        if target is None:
            continue
        gold = _gold_text(donor)
        key = (donor["question"], target["document_id"])
        if key in used:
            continue
        if donor["fact_key"] == target["fact_key"]:
            continue
        if gold and gold.lower() in target["context"].lower():
            continue
        used.add(key)
        plan = parse_question(donor["question"])
        base_doc = f"{split}:{target['domain']}:{_digest(target['context'])}"
        neg = {
            "question": donor["question"],
            "context": target["context"],
            "gold_spans": [],
            "answer_type": donor["answer_type"],
            "domain": target["domain"],
            "split": split,
            "source": donor["source"],
            "document_id": base_doc,
            "template_family": donor["template_family"],
            "fact_key": None,
            "required_fact": donor["required_fact"],
            "context_fact_keys": [target["fact_key"]],
            "negative": "cross_context_fact_key",
            "negative_evidence": {
                "donor_document_id": donor["document_id"],
                "target_fact_key": target["fact_key"],
                "gold_absent": gold.lower() not in target["context"].lower(),
                "anchors": list(plan.constraints.required_anchors),
            },
        }
        out.append(neg)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--old", type=Path, default=OLD)
    args = ap.parse_args()
    old = firewall.assert_open_path(args.old, "open data builder")
    rows = [json.loads(line) for line in old.read_text().splitlines() if line.strip()]
    for row in rows:
        firewall.assert_open_source(row.get("source"))
    rng = random.Random(20261230)
    # Domain-disjoint splits. Existing open synthetic rows are assigned by
    # domain; fresh final rows are generated with a separate RNG and are not
    # inspected during candidate design.
    train_src = _pick(rows, "manual", 240, rng) + _pick(rows, "literature", 240, rng)
    calib_src = (_pick(rows, "archaic", 220, rng)
                 + _pick(rows, "definition", 140, rng)
                 + _pick(rows, "dory", 60, rng))
    final_src = base._legal(random.Random(20261231), "final", 320)
    final_unans = base._unanswerable(random.Random(20261232), "final", 90)
    for row in final_unans:
        row["domain"] = "legal_unanswerable"
    final_src.extend(final_unans)
    # Additional final-only domains keep >=6 domains in the untouched suite.
    for domain, fn, count, seed in (
            ("final_manual", base._manual, 80, 20261233),
            ("final_literature", base._literature, 80, 20261234),
            ("final_archaic", base._archaic, 60, 20261235),
            ("final_definition", base._definitions, 60, 20261236)):
        extra = fn(random.Random(seed), "final", count)
        for row in extra:
            row["domain"] = domain
        final_src.extend(extra)
    splits = {
        "train": [_prepare(r, "train", str(r.get("source") or "synthetic")) for r in train_src],
        "calib": [_prepare(r, "calib", str(r.get("source") or "synthetic")) for r in calib_src],
        "final": [_prepare(r, "final", str(r.get("source") or "synthetic")) for r in final_src],
    }
    for split in ("train", "calib", "final"):
        splits[split].extend(_cross_context_negatives(
            splits[split], split, max(40, len(splits[split]) // 5), rng))
        rng.shuffle(splits[split])
    all_rows = splits["train"] + splits["calib"] + splits["final"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in all_rows:
        key = (row["split"], row["domain"])
        counts[key] = counts.get(key, 0) + 1
    print("rows", len(all_rows), "counts",
          {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())})


if __name__ == "__main__":
    main()
