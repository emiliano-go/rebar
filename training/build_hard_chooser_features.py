#!/usr/bin/env python3
"""Build open-domain chooser features with hard negatives and abstention rows.

Sources: existing open_data_v2 (synthetic open domains) and open Dory rows.
No Bible or SQuAD data is used for fitting or selection. Negative rows are
existing unanswerable rows, valid missing-fact questions about absent
attributes, and near-miss entity substitutions.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import choose, engine  # noqa: E402
from organ.grounded.quote import spans  # noqa: E402
from training import build_grounded_open_data as _gen  # noqa: E402

OPEN = Path("/data/agent-work/grounded_training/open_data_v2.jsonl")
DORY = Path("/data/agent-work/open_mt/natural_dev/dory/grounded_calib.jsonl")
OUT = Path("/data/agent-work/grounded_training/hard_chooser_features.jsonl")


def _load_open():
    return [json.loads(line) for line in OPEN.read_text().splitlines() if line.strip()]


def _load_dory():
    rows = [json.loads(line) for line in DORY.read_text().splitlines() if line.strip()]
    out = []
    for i, r in enumerate(rows):
        split = "train" if i < 30 else ("calib" if i < 45 else "holdout")
        out.append({
            "question": r.get("question", ""),
            "context": r.get("context", ""),
            "gold_spans": [{"text": g} for g in (r.get("gold") or [])],
            "domain": "dory", "split": split, "source": "dory_open",
            "kind": r.get("kind", "answerable"),
        })
    return out


def _gold_texts(row):
    return [str(g.get("text") if isinstance(g, dict) else g).strip()
            for g in (row.get("gold_spans") or []) if str(g).strip()]


def _missing_fact(context: str, rng) -> str | None:
    """A question about an attribute the context does not state."""
    low = context.lower()
    options = []
    for person in _gen.PEOPLE:
        if person.lower() in low:
            if "born" not in low and "birth" not in low:
                options.append(f"When was {person} born?")
            if "employee number" not in low:
                options.append(f"What is {person}'s employee number?")
            if "salary" not in low:
                options.append(f"What salary does {person} earn?")
    for place in _gen.PLACES:
        if place.lower() in low:
            if "budget" not in low:
                options.append(f"What is the annual budget of the {place} office?")
            if "population" not in low:
                options.append(f"What is the population of {place}?")
            if "founded" not in low:
                options.append(f"When was {place} founded?")
            if "manager" not in low:
                options.append(f"Who manages the {place} office?")
    for device in _gen.DEVICES:
        if device.lower() in low:
            if "manufactur" not in low:
                options.append(f"Who manufactures the {device}?")
            if "color" not in low:
                options.append(f"What color is the {device}?")
            if "serial number" not in low:
                options.append(f"What is the serial number of the {device}?")
            if "installed" in low and "because" not in low and "why" not in low:
                options.append(f"Why was the {device} installed?")
    return rng.choice(options) if options else None


def _near_miss(question: str, context: str, rng) -> str | None:
    """Replace a named entity in an answerable question with an absent entity."""
    low = context.lower()
    choices = []
    for values in (_gen.PEOPLE, _gen.PLACES, _gen.DEVICES):
        present = [v for v in values if v in question and v.lower() in low]
        absent = [v for v in values if v.lower() not in low]
        if present and absent:
            choices.append((present, absent))
    if not choices:
        return None
    present, absent = rng.choice(choices)
    old, new = rng.choice(present), rng.choice(absent)
    if old not in question:
        return None
    changed = re.sub(rf"\b{re.escape(old)}\b", new, question, count=1)
    return changed if changed != question else None


def _make_sample(syn, dory, split, pos_n, missing_n, near_n, rng):
    pos_pool = [r for r in syn if r.get("split") == split
                and r.get("gold_spans") and not _is_dory(r)]
    neg_pool = [r for r in syn if r.get("split") == split and not r.get("gold_spans")]
    rng.shuffle(pos_pool)
    selected = []
    for r in pos_pool[:pos_n]:
        selected.append({"question": r["question"], "context": r["context"],
                         "gold_spans": r["gold_spans"], "domain": r.get("domain"),
                         "split": split, "source": "synthetic",
                         "row_kind": "answerable", "negative": "gold"})
    # Keep all existing unanswerable rows and Dory rows.
    for r in neg_pool:
        selected.append({"question": r["question"], "context": r["context"],
                         "gold_spans": [], "domain": r.get("domain"),
                         "split": split, "source": "synthetic",
                         "row_kind": "unanswerable", "negative": "existing_unanswerable"})
    for r in dory:
        if r["split"] != split:
            continue
        g = _gold_texts(r)
        selected.append({"question": r["question"], "context": r["context"],
                         "gold_spans": r["gold_spans"], "domain": "dory",
                         "split": split, "source": "dory_open",
                         "row_kind": "answerable" if g else "unanswerable",
                         "negative": "none" if g else f"dory_{r.get('kind','unanswerable')}"})
    # Valid hard negatives: ask about an attribute absent from a same-split
    # context (topic/entity overlap, no stated answer). Never pair two
    # potentially answerable template rows as negatives.
    contexts = []
    for r in syn:
        if r.get("split") == split and r.get("context"):
            contexts.append(r)
    rng.shuffle(contexts)
    made = 0
    for r in contexts:
        if made >= missing_n:
            break
        q = _missing_fact(r["context"], rng)
        if not q:
            continue
        selected.append({"question": q, "context": r["context"],
                         "gold_spans": [], "domain": r.get("domain"),
                         "split": split, "source": "synthetic",
                         "row_kind": "unanswerable", "negative": "missing_fact"})
        made += 1
    made = 0
    for r in contexts:
        if made >= near_n:
            break
        q = _near_miss(r["question"], r["context"], rng)
        if not q:
            continue
        selected.append({"question": q, "context": r["context"],
                         "gold_spans": [], "domain": r.get("domain"),
                         "split": split, "source": "synthetic",
                         "row_kind": "unanswerable", "negative": "near_miss"})
        made += 1
    return selected


def _is_dory(row):
    return row.get("source") == "dory" or row.get("domain") == "dory"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rng = random.Random(20261229)
    syn = _load_open()
    dory = _load_dory()
    settings = {
        "train": (240, 160, 120),
        "calib": (140, 100, 80),
        "holdout": (240, 120, 80),
    }
    chosen = []
    for split, (pos_n, missing_n, near_n) in settings.items():
        part = _make_sample(syn, dory, split, pos_n, missing_n, near_n, rng)
        chosen.extend(part)
        c = collections.Counter(r["row_kind"] for r in part)
        print(split, len(part), dict(c), "no-gold share",
              round(c["unanswerable"] / max(1, len(part)), 3), flush=True)
    reader, ranker, verifier = engine._models()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(chosen):
            q, ctx = row["question"], row["context"]
            if not q or not ctx:
                continue
            docs = [ctx]
            pool = spans(docs)
            if not pool:
                continue
            sents = [docs[s.src][s.start:s.start + s.length] for s in pool]
            try:
                feats = choose.features(q, docs, pool, reader, ranker, verifier)
            except Exception as exc:
                print("skip", idx, type(exc).__name__, exc, flush=True)
                continue
            golds = [g.lower() for g in _gold_texts(row)]
            labels = [int(any(g in s.lower() for g in golds)) if golds else 0 for s in sents]
            rid = f"{row['split']}-{row['source']}-{row['negative']}-{idx}"
            for s, f, y in zip(sents, feats, labels):
                fh.write(json.dumps({
                    "split": row["split"], "domain": row["domain"],
                    "source": row["source"], "row_id": rid, "question": q,
                    "sentence": s, "features": f, "label": y, "gold": golds,
                    "row_kind": row["row_kind"], "negative": row["negative"],
                }) + "\n")
            rows_written += 1
            if idx % 50 == 0:
                print("processed", idx, "/", len(chosen), flush=True)
    print("rows", rows_written, "out", args.out, flush=True)


if __name__ == "__main__":
    main()
