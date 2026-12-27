#!/usr/bin/env python3
"""Audit what a composer actually receives from dumped web packets.

Reports, per split, where the gold answer appears:
  answer, answer_raw, alternatives, candidates, evidence, chunks (payload),
  hop evidence, event candidate spans, and full fetched/ranked passage pool.
Read-only diagnostic; uses gold labels only to score coverage.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]

import bfcl_v4_official as V4  # noqa: E402
from web_oracle_ablation import _setup  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--category", default="no_snippet")
    ap.add_argument("--split", default="all")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _setup()
    checker = V4._official_agentic_checker()
    category = ("web_search_base" if args.category == "base"
                else "web_search_no_snippet")
    entries = V4.load_instances(V4.dataset_path(category, V4.data_dir()))
    possible = V4.load_possible_list(category, V4.data_dir())
    gold_by_id = {}
    for idx, entry in enumerate(entries):
        gold_by_id[entry.get("id")] = possible[idx] if idx < len(possible) else []

    def valid(value, gold):
        if not value or not gold:
            return False
        try:
            return bool(checker(str(value), gold).get("valid"))
        except Exception:
            return False

    def any_valid(values, gold):
        return any(valid(v, gold) for v in values)

    rows = []
    with open(args.dump, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))

    def split_of(rid: str) -> str:
        try:
            n = int(str(rid).split("_")[-1])
        except Exception:
            return "unknown"
        if n < 20:
            return "guard"
        if n < 40:
            return "dev"
        return "holdout"

    if args.split != "all":
        rows = [r for r in rows if split_of(r.get("id", "")) == args.split]

    keys = ("primary", "answer_raw", "alternatives", "candidates",
            "evidence", "chunks", "hop_evidence", "event_candidates",
            "event_chunks", "pool")
    counts = defaultdict(lambda: defaultdict(int))
    details = []
    for rec in rows:
        rid = rec.get("id")
        gold = gold_by_id.get(rid, [])
        res = rec.get("result") or {}
        evs = rec.get("events") or []
        prim = valid(res.get("answer"), gold)
        answer_raw = valid(res.get("answer_raw"), gold)
        alts = any_valid(res.get("alternatives") or [], gold)
        cands = [c.get("answer") for c in (res.get("candidates") or [])
                 if isinstance(c, dict)]
        cands_ok = any_valid(cands, gold)
        ev_texts = [e.get("text") for e in (res.get("evidence") or [])
                    if isinstance(e, dict)]
        ev_ok = any_valid(ev_texts, gold)
        chunk_texts = [c.get("text") for c in (res.get("chunks") or [])
                       if isinstance(c, dict)]
        chunks_ok = any_valid(chunk_texts, gold)
        hop_ev = [h.get("evidence") for h in (res.get("hops") or [])
                  if isinstance(h, dict)]
        hop_ok = any_valid(hop_ev, gold)
        event_cands = []
        event_chunk_texts = []
        event_pool_texts = []
        for ev in evs:
            for c in ev.get("candidates") or []:
                event_cands.append(c.get("answer"))
            for key in ("ranked", "passages"):
                for p in ev.get(key) or []:
                    if isinstance(p, dict):
                        event_pool_texts.append(
                            (str(p.get("title") or "") + ". "
                             + str(p.get("text") or "")))
        event_cands_ok = any_valid(event_cands, gold)
        event_chunks_ok = any_valid(event_pool_texts, gold)
        # pool: all fetched/ranked passages seen in events, plus payload chunks
        pool_ok = event_chunks_ok or chunks_ok
        vals = {
            "primary": prim, "answer_raw": answer_raw,
            "alternatives": alts, "candidates": cands_ok,
            "evidence": ev_ok, "chunks": chunks_ok,
            "hop_evidence": hop_ok, "event_candidates": event_cands_ok,
            "event_chunks": event_chunks_ok, "pool": pool_ok,
        }
        sp = split_of(str(rid))
        for k, v in vals.items():
            counts[sp][k] += int(bool(v))
        counts[sp]["n"] += 1
        details.append({
            "id": rid, "split": sp, "gold": gold,
            "answer": res.get("answer"), "answer_raw": res.get("answer_raw"),
            "format_hint": res.get("format_hint"),
            "n_candidates": len(cands), "n_chunks": len(chunk_texts),
            "abstain_recommended": res.get("abstain_recommended"),
            "confidence_signals": res.get("confidence_signals"),
            "flags": vals,
        })

    summary = {}
    for sp in ("guard", "dev", "holdout"):
        if counts[sp]["n"]:
            n = counts[sp]["n"]
            summary[sp] = {
                "n": n,
                **{k: round(100.0 * counts[sp][k] / n, 1)
                   for k in keys if k != "n"},
            }
    print(json.dumps(summary, indent=2))
    rec = [d for d in details if d["flags"]["pool"] and not d["flags"]["primary"]]
    print("recoverable-in-pool but primary wrong: %d" % len(rec))
    for d in rec[:25]:
        f = d["flags"]
        print(" ", d["id"], d["split"], "gold=", str(d["gold"])[:30],
              "ans=", repr(d["answer"])[:30],
              "cand=%s chunks=%s ev=%s eventcand=%s pool=%s" % (
                  f["candidates"], f["chunks"], f["evidence"],
                  f["event_candidates"], f["pool"]))
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"summary": summary, "rows": details}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
