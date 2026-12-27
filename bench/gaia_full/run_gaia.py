#!/usr/bin/env python3
"""GAIA adapter for the whole REBAR engine.

One ToolCtl per task, one question per task, and every answer is a turn
result - this harness has no model and no gold-answer access. Two
protocols:

  direct    one engine turn with the question verbatim.
  scaffold  up to --max-turns turns. The extra turns only follow what the
            engine itself asked for (skip an unroutable plan step, run the
            web search it offered, hand retrieved text back for a short
            final answer, restate a clarify). See common.next_gaia_prompt.

Scoring is the official GAIA `question_scorer` (exact match after
normalisation) on the final answer. `any_span` is a secondary upper bound
that asks whether the gold answer appears exactly in any line or
sentence the engine produced; it is not the official metric.

The dataset is the public text-only mirror (see README) because the
official HF repo is gated; test-split answers are hidden officially and
this harness never uses the mirror's answer column for the test split.

Run:
  python bench/gaia_gdpval/run_gaia.py --split validation --protocol scaffold
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
from gaia_scorer import question_scorer  # noqa: E402

DEFAULT_DATA_ROOT = Path("/data/agent-work/tmp/gaia_gdpval/gaia_text_only/data")
DEFAULT_OUT = Path("/data/agent-work/tmp/gaia_gdpval/results")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="validation",
                    choices=["validation", "test"])
    ap.add_argument("--data", default=None,
                    help="parquet file (default: the text-only mirror)")
    ap.add_argument("--attachments", default=None,
                    help="directory holding GAIA attachment files (optional)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0, help="0 = every row")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--with-attachments", action="store_true",
                    help="keep only rows that carry an attachment")
    ap.add_argument("--parity", default="", choices=["", "even", "odd"],
                    help="keep rows at even or odd dataset positions "
                         "(0-based); dev uses even, odd is reported apart")
    ap.add_argument("--levels", default="",
                    help="comma list of GAIA levels, e.g. 1,2")
    ap.add_argument("--protocol", default="scaffold",
                    choices=["direct", "scaffold"])
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--user", default="gaia-bench")
    ap.add_argument("--resume", action="store_true",
                    help="skip task ids already in the JSONL")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def load_rows(path, split):
    import pandas as pd
    frame = pd.read_parquet(path)
    wanted = {"task_id", "Question", "Level"}
    if split == "validation":
        wanted.add("Final answer")
    missing = wanted - set(frame.columns)
    if missing:
        raise SystemExit("dataset is missing columns: %s" % sorted(missing))
    return frame


def attachment_files(row, attachments_root):
    """The ``(name, path)`` uploads for one row, or None when it has none.

    GAIA carries one optional attachment per row as ``file_name`` /
    ``file_path`` (relative to the dataset root, e.g. ``2023/validation/x.pdf``).
    The engine's upload contract is ``handle(files=[(name, abs_path), ...])``,
    filed into the documents inbox. A missing attachment file is skipped so a
    text-only mirror (empty file_name) runs unchanged."""
    name = (getattr(row, "file_name", "") or "").strip()
    rel = (getattr(row, "file_path", "") or "").strip()
    if not name or not rel:
        return None
    if attachments_root is None:
        return None
    # resolve against the root, accepting either the full relative path or
    # just the basename (the mirror and the official tree differ).
    candidates = [Path(attachments_root) / rel,
                  Path(attachments_root) / Path(rel).name]
    for cand in candidates:
        if cand.is_file():
            return [(name, str(cand))]
    return None


def main(argv=None):
    args = parse_args(argv)
    native = common.preflight()
    print("native: %s" % native, flush=True)
    data = Path(args.data) if args.data else (
        DEFAULT_DATA_ROOT / ("%s-00000-of-00001.parquet" % args.split))
    if not data.exists():
        raise SystemExit("dataset not found: %s (see bench/gaia_gdpval/README.md)"
                         % data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "%s_%s" % (args.split, args.protocol)
    jsonl = out / ("gaia_%s.jsonl" % tag)
    summary_path = out / ("gaia_%s_summary.json" % tag)

    frame = load_rows(data, args.split)
    levels = {x.strip() for x in args.levels.split(",") if x.strip()}
    rows = []
    for position, (_, row) in enumerate(frame.iterrows()):
        if args.parity and position % 2 != (0 if args.parity == "even" else 1):
            continue
        if levels and str(int(row["Level"])) not in levels:
            continue
        if args.with_attachments and not str(row.get("file_name") or "").strip():
            continue
        rows.append(row)
    if args.offset:
        rows = rows[args.offset:]
    if args.limit:
        rows = rows[:args.limit]

    done = {r["task_id"] for r in common.read_jsonl(jsonl)} if args.resume else set()
    engine_ctl = common.bootstrap_engine()
    write = common.jsonl_writer(jsonl)
    work = Path(tempfile.mkdtemp(prefix="gaia_work_", dir=str(out)))
    started = time.time()

    for index, row in enumerate(rows, 1):
        task_id = row["task_id"]
        if task_id in done:
            continue
        level = int(row["Level"])
        question = row["Question"]
        data_dir = work / task_id
        data_dir.mkdir(parents=True, exist_ok=True)
        ctl = engine_ctl(user=args.user, data=str(data_dir))
        files = attachment_files(row, args.attachments)
        trace = common.run_gaia_task(ctl, question, task_id,
                                     protocol=args.protocol,
                                     max_turns=args.max_turns,
                                     files=files)
        record = {
            "task_id": task_id,
            "level": level,
            "question": question,
            "attachments": [name for name, _ in (files or [])],
            "protocol": args.protocol,
            "latency_ms": trace["latency_ms"],
            "error": trace["error"],
            "turns": [{k: v for k, v in turn.items() if k != "result"}
                      for turn in trace["turns"]],
            "results": [turn.get("result") for turn in trace["turns"]],
        }
        if args.split == "validation":
            gold = str(row["Final answer"])
            record["gold"] = gold
            record.update(common.score_trace(trace, gold, question_scorer))
        write(record)
        if not args.quiet:
            mark = ("correct" if record.get("strict") else
                    ("span" if record.get("any_span") else "-"))
            print("[%d/%d] L%d %s %s %.1fs" % (
                index, len(rows), level, task_id[:8], mark,
                trace["latency_ms"] / 1000), flush=True)

    run_rows = common.read_jsonl(jsonl)
    summary = {
        "benchmark": "GAIA",
        "split": args.split,
        "protocol": args.protocol,
        "max_turns": args.max_turns,
        "dataset": str(data),
        "dataset_sha256": common.file_sha256(data),
        "scorer": "official question_scorer (exact match after normalisation)",
        "commit": common.repo_commit(),
        "python": sys.version.split()[0],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z",
                                   time.localtime(started)),
        "elapsed_s": round(time.time() - started, 1),
        "rows": len(run_rows),
        "by_level": common.summarize_gaia(run_rows),
        "direct_protocol_by_level": (
            common.summarize_first_turn(run_rows, question_scorer)
            if args.split == "validation" else None),
    }
    common.write_json(summary_path, summary)
    print("\nGAIA %s / %s: %d rows" % (args.split, args.protocol, len(run_rows)))
    for name, stats in summary["by_level"].items():
        acc = "unscored" if stats["accuracy"] is None else stats["accuracy"]
        print("  level %-4s n=%-4d scored=%-4d correct=%-4d acc=%-9s "
              "any_span=%-4d median=%sms" % (
                  name, stats["n"], stats["scored"], stats["correct"], acc,
                  stats["any_span_correct"], stats["latency"]["median_ms"]))
    print("wrote %s and %s" % (jsonl, summary_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
