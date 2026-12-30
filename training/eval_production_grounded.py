#!/usr/bin/env python3
"""Open-only production-path evaluation for grounded QA.

This uses the same engine.answer_question docs route as production (including
retrieve/RRF/reply/decision), not a feature-table shortcut. Diagnostic corpora
are refused by the firewall.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import time
from pathlib import Path

from organ.grounded import engine
from training import firewall

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("/data/agent-work/grounded_training/open_data_v2.jsonl")
DEFAULT_OUT = Path("/data/agent-work/grounded_training/production_open_eval.json")
METRIC_SCHEMA_VERSION = 2


def _gold_spans(row: dict) -> list[dict]:
    raw = row.get("gold_spans") or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = ast.literal_eval(raw)
    return list(raw or [])


def _gold_text(row: dict) -> str:
    spans = _gold_spans(row)
    return " ".join(str(s.get("text", "")) for s in spans).strip().lower()


def citation_summary(citation_ok: int, citation_bad: int,
                     answerable_rows: int) -> dict:
    """Citation metrics that stay undefined when there was nothing to check.

    `citation_validity` is the share of answered rows whose citations were
    valid; it is None when no answer was given. `citation_coverage` is the
    share of answerable rows that produced an answer (and therefore a
    citation check). Both are None when their denominator is empty so a gate
    cannot mistake "nothing checked" for "everything correct".
    """
    answered = citation_ok + citation_bad
    return {
        "citation_validity": (citation_ok / answered) if answered else None,
        "citation_coverage": (answered / answerable_rows) if answerable_rows else None,
        "citation_answered": answered,
        "answerable_rows": answerable_rows,
    }


def _make_search(corpus: list[dict]):
    """Deterministic lexical retriever over a small open document pool."""
    docs = [(f"open-{i}.md", str(row.get("context") or "")) for i, row in enumerate(corpus)]
    token_re = re.compile(r"[A-Za-z0-9_]+")

    def search(query: str, limit: int = 16):
        q = {w.lower() for w in token_re.findall(query) if len(w) > 2}
        scored = []
        for name, text in docs:
            words = {w.lower() for w in token_re.findall(text)}
            overlap = len(q & words)
            if overlap or len(docs) <= 1:
                scored.append((overlap, len(text), name, text))
        scored.sort(key=lambda x: (-x[0], x[2]))
        return [("### " + name + "\n" + text, name) for _s, _l, name, text in scored[:limit]]
    return search, docs


def build_pool(rows: list[dict], index: int) -> list[dict]:
    """Build the evaluation context pool for one row.

    Answerable rows keep two deterministic same-split distractors so retrieval
    and selection remain exercised. Unanswerable rows are evaluated against
    their own supplied context only: adding neighboring rows can introduce an
    answering sentence that the row's gold-free target never had, turning an
    abstention test into a pooled-evidence false answer.
    """
    row = rows[index]
    pool = [row]
    if row.get("gold_spans"):
        for off in (1, 2):
            if len(rows) > 1:
                pool.append(rows[(index + off) % len(rows)])
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--candidate", type=Path, default=None,
                    help="Candidate folder containing models/rust and models_rust_new")
    ap.add_argument("--answerability", type=Path, default=None,
                    help="Override the passage answerability selector artifact")
    ap.add_argument("--alt-candidate", type=Path, default=None,
                    help="Alternative candidate stream for the two-stream selector")
    args = ap.parse_args()
    data = firewall.assert_open_path(args.data, "production evaluation")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("split") == args.split]
    for r in rows:
        firewall.assert_open_row(r, "production evaluation")
    if args.limit:
        rows = rows[:args.limit]
    if args.candidate is not None:
        from model import rust_encoder
        import organ.grounded.choose as choose
        base = args.candidate
        rust_encoder.MODELS = base / "models" / "rust"
        if (base / "onnx").exists():
            rust_encoder.ONNX_ROOT = base / "onnx"
        choose.VERIFIER = base / "models_rust_new" / "verifier"
        engine._models.cache_clear()
    if args.answerability is not None:
        from organ.grounded import answerability
        answerability.ARTIFACT = args.answerability
    if args.alt_candidate is not None:
        from model import rust_encoder
        import organ.grounded.choose as choose
        base = args.alt_candidate
        onnx_root = base / "onnx" if (base / "onnx").exists() else None
        alt_reader = rust_encoder.Reader(
            base / "models" / "rust" / "reader", onnx_root=onnx_root)
        alt_ranker = rust_encoder.Ranker(
            base / "models" / "rust" / "ranker", onnx_root=onnx_root)
        alt_verifier = rust_encoder.Ranker(
            base / "models_rust_new" / "verifier", onnx_root=onnx_root)
        choose.ALT_MODELS = (alt_reader, alt_ranker, alt_verifier)
    stats = collections.Counter()
    by_kind = collections.defaultdict(collections.Counter)
    by_domain = collections.defaultdict(collections.Counter)
    citation_ok = 0
    citation_bad = 0
    silent_truncation = 0
    answerable_rows = 0
    latencies: list[float] = []
    examples = []
    for idx, row in enumerate(rows):
        pool = build_pool(rows, idx)
        search, _docs = _make_search(pool)
        t0 = time.perf_counter()
        out = engine.answer_question(row.get("question", ""), search)
        latencies.append(time.perf_counter() - t0)
        status = out.get("status")
        value = str(out.get("value") or "")
        why = out.get("why") if isinstance(out.get("why"), dict) else {}
        if int(why.get("truncated_regions", 0) or 0) > 0:
            silent_truncation += 1
        if status == "done":
            quotes = re.findall(r"“([^”]+)”", value)
            valid = bool(quotes) and all(
                any(q in str(doc.get("context") or "") for doc in pool)
                for q in quotes
            )
            if valid:
                citation_ok += 1
            else:
                citation_bad += 1
        gold = _gold_text(row)
        if gold:
            answerable_rows += 1
        if not gold:
            outcome = "right" if status == "abstain" else "wrong"
            kind = "unanswerable"
        elif status == "abstain":
            outcome = "declined"
            kind = "answerable"
        elif gold and gold in value.lower():
            outcome = "right"
            kind = "answerable"
        else:
            outcome = "wrong"
            kind = "answerable"
        stats[outcome] += 1
        by_kind[kind][outcome] += 1
        by_domain[row.get("domain", "unknown")][outcome] += 1
        if len(examples) < 8 and outcome != "right":
            examples.append({"question": row.get("question"), "gold": gold,
                             "outcome": outcome, "status": status,
                             "value": value[:160]})
    citations = citation_summary(citation_ok, citation_bad, answerable_rows)
    result = {
        "data": str(data), "split": args.split, "rows": len(rows),
        "route": "engine.answer_question", "loop": os.environ.get("REBAR_LOOP", "0"),
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "overall": dict(stats),
        "citation_valid": citation_ok,
        "citation_invalid": citation_bad,
        **citations,
        "silent_truncation": silent_truncation,
        "latency_mean_seconds": (sum(latencies) / len(latencies) if latencies else 0.0),
        "latency_p95_seconds": (
            sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            if latencies else 0.0),
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "by_domain": {k: dict(v) for k, v in sorted(by_domain.items())},
        "examples": examples,
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
