#!/usr/bin/env python3
"""Pillar 1: grounded QA and abstention on SQuAD v2 and FaithEval.

Reproducibility: the run re-executes itself with ``PYTHONHASHSEED=0`` (set
iteration order in the consumer must not move a span), records the REBAR
commit and the relevant environment, and writes EVERY per-item row, not a
20-row sample.  The reported SQuAD v2 aggregate is the official one
(no-answer counts as correct EM/F1 on impossible questions) and is reported
beside the answerable-only EM/F1, the no-answer score and P-none.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

# Set iteration order in the consumer depends on the hash seed; a benchmark
# number that moves between two runs of the same code is not a measurement.
# Re-exec before any REBAR import so the whole run has one seed.
if (os.environ.get("PYTHONHASHSEED") != "0"
        and not os.environ.get("_REBAR_QA_REEXEC")):
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["_REBAR_QA_REEXEC"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from common import (Context, em, f1, latency_summary, load_prepared, norm,  # noqa: E402
                    rss_mb, write_json)


def _official(rows):
    """Official SQuAD v2 aggregate: an impossible row's gold is no answer.

    A prediction of the empty string on an impossible question scores EM 1
    and F1 1 exactly as the official evaluator does; an answered impossible
    question scores 0.  Answerable rows use ordinary EM/F1.  This is the
    number published as SQuAD v2 EM/F1, and it is NOT the answerable-only
    mean, which is reported separately.
    """
    n = len(rows)
    if not n:
        return {"n": 0, "em": 0.0, "f1": 0.0}
    e = f = 0.0
    for r in rows:
        if r["impossible"]:
            ok = 1.0 if r["abstain"] else 0.0
            e += ok
            f += ok
        else:
            e += r["em"]
            f += r["f1"]
    return {"n": n, "em": round(e / n, 4), "f1": round(f / n, 4)}


def score_rows(rows, impossible=False):
    n = len(rows)
    if not n:
        return {"n": 0}
    answered = [r for r in rows if not r["abstain"]]
    abstained = n - len(answered)
    out = {
        "n": n,
        "answered": len(answered),
        "abstained": abstained,
        "em": round(sum(r["em"] for r in rows) / n, 4),
        "f1": round(sum(r["f1"] for r in rows) / n, 4),
        "answerable_recall": round(len(answered) / n, 4),
    }
    if impossible:
        out.update({
            "precision_none": round(abstained / n, 4),
            "false_positive_rate": round(len(answered) / n, 4),
            "no_answer_em": round(abstained / n, 4),
        })
    return out


def _summary(rows, impossible):
    answerable = [r for r in rows if not r["impossible"]]
    imp = [r for r in rows if r["impossible"]]
    out = {
        "official": _official(rows),
        "answerable": score_rows(answerable),
    }
    if imp:
        out["impossible"] = score_rows(imp, impossible=True)
    return out


def squad(limit=None):
    data = load_prepared("squad2_1k.json")
    rows = {"span": [], "full": []}
    lat = {"span": [], "full": []}
    asked = 0
    for p in data["paragraphs"]:
        with Context(p["context"], "paragraph.txt") as ctx:
            for qa in p["qas"]:
                if limit is not None and asked >= limit:
                    break
                asked += 1
                golds = [a["text"] for a in qa.get("answers") or []]
                impossible = bool(qa.get("is_impossible"))
                for mode in ("span", "full"):
                    status, value, span, ms = ctx.ask(qa["question"], mode)
                    lat[mode].append(ms)
                    abstain = status == "abstain"
                    pred = "" if abstain else (value if isinstance(value, str) else str(value))
                    if impossible:
                        e = f = 0
                    else:
                        e = em(pred, golds) if pred else 0
                        f = f1(pred, golds) if pred else 0.0
                    rows[mode].append({
                        "id": qa.get("id"),
                        "question": qa["question"],
                        "impossible": impossible,
                        "status": status,
                        "reason": None if not abstain else str(value),
                        "pred": pred[:500],
                        "golds": golds,
                        "em": e, "f1": round(f, 4),
                        "abstain": abstain, "ms": round(ms, 2),
                    })
        if limit is not None and asked >= limit:
            break
    out = {"benchmark": "SQuAD v2 dev 1k slice", "slice": "seed-42 random 1k qas",
           "dataset": data["dataset"], "split": data["split"],
           "answerable": sum(1 for r in rows["span"] if not r["impossible"]),
           "impossible": sum(1 for r in rows["span"] if r["impossible"]),
           "modes": {}}
    for mode in ("span", "full"):
        out["modes"][mode] = _summary(rows[mode], impossible=True)
        out["modes"][mode]["latency_ms"] = latency_summary(lat[mode])
    out["rows"] = rows
    out["examples"] = rows["span"][:20]
    out["peak_rss_mb"] = rss_mb()
    return out


def faitheval(limit=None):
    out = {"benchmark": "FaithEval", "slices": {}}
    for name, impossible in [("faitheval_inconsistent_500.json", False),
                             ("faitheval_unanswerable_500.json", True)]:
        data = load_prepared(name)
        rows = {"span": [], "full": []}
        lat = {"span": [], "full": []}
        items = data["rows"] if limit is None else data["rows"][:limit]
        for item in items:
            golds = item.get("answers") or ["unanswerable"]
            if isinstance(golds, str):
                golds = [golds]
            with Context(item["context"], "context.txt") as ctx:
                for mode in ("span", "full"):
                    status, value, span, ms = ctx.ask(item["question"], mode)
                    lat[mode].append(ms)
                    abstain = status == "abstain"
                    pred = "" if abstain else (value if isinstance(value, str) else str(value))
                    if impossible:
                        e = f = 0
                        relaxed = 0
                    else:
                        e = em(pred, golds) if pred else 0
                        f = f1(pred, golds) if pred else 0.0
                        pn = norm(pred)
                        relaxed = int(bool(pn) and any(
                            norm(g) and (norm(g) in pn or pn in norm(g)) for g in golds))
                    rows[mode].append({
                        "id": item["id"], "question": item["question"],
                        "subset": item.get("subset"), "status": status,
                        "reason": str(value) if abstain else None,
                        "pred": pred[:500], "golds": golds,
                        "em": e, "f1": round(f, 4), "relaxed": relaxed,
                        "abstain": abstain, "ms": round(ms, 2),
                    })
        key = "unanswerable" if impossible else "inconsistent"
        out["slices"][key] = {"dataset": data["dataset"], "n": len(rows["span"]),
                              "modes": {}, "rows": rows,
                              "examples": rows["span"][:10]}
        for mode in ("span", "full"):
            rr = rows[mode]
            out["slices"][key]["modes"][mode] = {
                "metrics": score_rows(rr, impossible=impossible),
                "relaxed_accuracy": round(sum(r["relaxed"] for r in rr) / len(rr), 4),
                "latency_ms": latency_summary(lat[mode]),
            }
    out["peak_rss_mb"] = rss_mb()
    return out


def _provenance():
    here = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    rev, dirty = "", None
    try:
        rev = subprocess.check_output(
            ["git", "-C", here, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", here, "status", "--porcelain"], text=True).strip())
    except Exception:
        pass
    keys = ("REBAR_ORGAN_RS_BIN", "REBAR_DECODER_RS_LIB", "REBAR_FASTPATH_LIB",
            "REBAR_ANSWER_ARB", "REBAR_PROSE_TAU", "REBAR_PROSE_READER",
            "PYTHONHASHSEED")
    return {"commit": rev, "dirty": dirty,
            "env": {k: os.environ.get(k) for k in keys if os.environ.get(k)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/qa.json")
    # Small limits exist for development runs; every reported number uses the
    # prepared 1k / 500 slices with no limit.
    ap.add_argument("--limit", type=int, default=None,
                    help="per-dataset item cap (development only)")
    args = ap.parse_args()
    t0 = time.time()
    result = {"pillar": "1. Grounded QA & Abstention",
              "provenance": _provenance(),
              "squad_v2": squad(args.limit),
              "faitheval": faitheval(args.limit),
              "seconds": round(time.time() - t0, 1),
              "not_run": {
                  "nq_open_context": "NQ-Open has questions+answers but no oracle/distractor context in the public release; a context-free score would not be the stated protocol."
              }}
    write_json(args.out, result)
    print("QA-DONE %.1fs" % result["seconds"])


if __name__ == "__main__":
    main()
