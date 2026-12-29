#!/usr/bin/env python3
"""Generate a fresh untouched final open split for Candidate B."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
import build_grounded_open_data as base  # noqa: E402
from organ.grounded import firewall  # noqa: E402


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _prep(row: dict) -> dict:
    q = str(row.get("question") or "")
    ctx = str(row.get("context") or "")
    gold = " ".join(
        str(g.get("text", "")) for g in (row.get("gold_spans") or [])
    ).strip()
    domain = str(row.get("domain"))
    doc = f"final:{domain}:{_digest(ctx)}"
    if gold:
        fk = _digest(q.lower() + "|" + gold.lower() + "|" + domain)
        req = {
            "fact_key": fk,
            "anchors": [],
            "predicate": None,
            "answer_type": str(row.get("answer_type") or "other"),
            "gold": gold,
            "document_id": doc,
        }
    else:
        fk = None
        req = None
    out = {
        "question": q,
        "context": ctx,
        "gold_spans": row.get("gold_spans") or [],
        "answer_type": row.get("answer_type") or "other",
        "domain": domain,
        "split": "final",
        "source": "synthetic",
        "document_id": doc,
        "template_family": domain + ":" + q.lower()[:48],
        "fact_key": fk,
        "required_fact": req,
        "context_fact_keys": [],
    }
    if not gold:
        out["negative"] = "existing_unanswerable"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/data/agent-work/grounded_training/open_v3_final_b.jsonl"),
    )
    args = ap.parse_args()
    plan = [
        ("b_legal", base._legal, 220, 20270101),
        ("b_legal_unans", base._unanswerable, 80, 20270102),
        ("b_manual", base._manual, 50, 20270103),
        ("b_literature", base._literature, 50, 20270104),
        ("b_archaic", base._archaic, 40, 20270105),
        ("b_definition", base._definitions, 40, 20270106),
    ]
    rows = []
    for domain, fn, count, seed in plan:
        for row in fn(random.Random(seed), "final", count):
            row["domain"] = domain
            row["split"] = "final"
            row["source"] = "synthetic"
            firewall.assert_open_source(row.get("source"))
            rows.append(row)
    rows = [_prep(row) for row in rows]
    rng = random.Random(20270107)
    answerable = [r for r in rows if r["gold_spans"]]
    for _ in range(220):
        d1, d2 = rng.sample(answerable, 2)
        if d1["fact_key"] == d2["fact_key"]:
            continue
        if d1["required_fact"]["gold"].lower() in d2["context"].lower():
            continue
        rows.append({
            **d2,
            "question": d1["question"],
            "gold_spans": [],
            "required_fact": d1["required_fact"],
            "fact_key": None,
            "context_fact_keys": [d2["fact_key"]],
            "negative": "cross_context_fact_key",
            "negative_evidence": {
                "donor_document_id": d1["document_id"],
                "target_fact_key": d2["fact_key"],
                "gold_absent": True,
            },
        })
    rng.shuffle(rows)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    print("wrote", args.out, "rows", len(rows),
          "answerable", sum(1 for r in rows if r["gold_spans"]))


if __name__ == "__main__":
    main()
