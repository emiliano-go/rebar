"""Bucket the failed rows of a BFCL v4 result JSON into failure classes.

Buckets come from the checker error_type string and, for memory and web rows, from
whether the reader had evidence. The mapping is in classify(). Rows that the data
cannot separate go to an explicit ambiguous bucket, never to a guessed one:

  wrong_call_count        wrong_count; irrelevance:called (a call where none expected)
  wrong_tool              wrong_func_name
  argument_binding        value_error:*, type_error:*, missing_required, dict_key
  unmatched_ambiguous     cannot_find_match: wrong tool, arguments or count, not separable
  state                   error type naming state, multi_turn or missing_step
  empty_turn              relevance:no_call
  reading                 memory row with evidence present but a wrong answer
  retrieval_or_reading    memory/web row without retrieved evidence, or web row: not separable
  adapter_error           harness exception (not a model failure)
  unclassified            anything else; listed by raw error_type

A printed list of "cannot be told apart" pairs is computed from which buckets occur in
the file, so the report never claims a split the data does not support.

Usage: python scripts/measure/failure_taxonomy.py [PATH] [--sample N] [--json]
With no path, the newest *.json under /data/agent-work/rebar-showcase/bfcl/ is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_DIR = Path("/data/agent-work/rebar-showcase/bfcl")

BUCKETS = (
    "wrong_call_count", "wrong_tool", "argument_binding", "unmatched_ambiguous",
    "state", "empty_turn", "reading", "retrieval_or_reading", "adapter_error",
    "unclassified",
)

INDISTINGUISHABLE = {
    "unmatched_ambiguous": "cannot_find_match does not say whether the tool, the "
                           "arguments or the call count was wrong",
    "retrieval_or_reading": "rows store no retrieved document for web and for memory "
                            "rows without evidence, so a miss in retrieval and a miss "
                            "in reading look the same",
    "state": "single-turn rows carry no state; a state bucket only exists if the "
             "checker names a state error",
    "argument_binding:copy_vs_normalize": "value_error:string does not store the gold "
                                          "value, so a copy error and a normalisation "
                                          "error cannot be told apart",
    "empty_turn:vs_retrieval": "an empty answer from a memory or web row could be no "
                               "call, no evidence or no reading",
}


def load_rows(payload: dict) -> list[dict]:
    rows = payload.get("rows")
    if isinstance(rows, dict):
        out = []
        for category, group in rows.items():
            if isinstance(group, list):
                for row in group:
                    out.append({**row, "_category": category})
        return out
    if isinstance(rows, list):
        category = str(payload.get("category") or "unknown")
        return [{**row, "_category": category} for row in rows]
    raise SystemExit("failure_taxonomy: payload has no rows")


def classify(row: dict) -> tuple[str, str]:
    """Return (bucket, raw error_type) for one failed row."""
    err = str(row.get("error_type") or "")
    if err.startswith("adapter_error"):
        return "adapter_error", err
    if "wrong_count" in err or err == "irrelevance:called":
        return "wrong_call_count", err
    if "wrong_func_name" in err:
        return "wrong_tool", err
    if err.startswith(("value_error", "type_error")) or "missing_required" in err \
            or "dict_key" in err:
        return "argument_binding", err
    if "cannot_find_match" in err:
        return "unmatched_ambiguous", err
    if any(word in err for word in ("state", "multi_turn", "missing_step")):
        return "state", err
    if err == "relevance:no_call":
        return "empty_turn", err
    if err.startswith(("memory:", "web:")) or "evidence" in row or "query" in row:
        # Memory rows keep the evidence the reader used; web rows keep no evidence.
        if row.get("evidence") is not None:
            return "reading", err
        return "retrieval_or_reading", err
    return "unclassified", err


def taxonomy(rows: list[dict]) -> dict:
    counts: Counter = Counter()
    by_type: dict[str, Counter] = defaultdict(Counter)
    samples: dict[str, list[str]] = defaultdict(list)
    skipped = 0
    failed = 0
    for row in rows:
        if "valid" not in row:
            skipped += 1
            continue
        if row.get("valid"):
            continue
        failed += 1
        bucket, err = classify(row)
        counts[bucket] += 1
        by_type[bucket][err] += 1
        samples[bucket].append("%s:%s" % (row.get("_category"), row.get("id")))
    present = {b for b in BUCKETS if counts.get(b)}
    notes: list[str] = []
    if "unmatched_ambiguous" in present:
        notes.append(INDISTINGUISHABLE["unmatched_ambiguous"])
    if "retrieval_or_reading" in present:
        notes.append(INDISTINGUISHABLE["retrieval_or_reading"])
    if "state" in present:
        notes.append(INDISTINGUISHABLE["state"])
    if any("value_error:string" in e for e in by_type["argument_binding"]):
        notes.append(INDISTINGUISHABLE["argument_binding:copy_vs_normalize"])
    if "retrieval_or_reading" in present and "empty_turn" in present:
        notes.append(INDISTINGUISHABLE["empty_turn:vs_retrieval"])
    return {
        "rows": len(rows), "failed": failed, "rows_without_valid": skipped,
        "buckets": {b: counts[b] for b in BUCKETS if counts.get(b)},
        "error_types": {b: dict(by_type[b].most_common()) for b in BUCKETS
                        if by_type.get(b)},
        "samples": {b: samples[b] for b in BUCKETS if samples.get(b)},
        "cannot_tell_apart": notes,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("path", nargs="?")
    p.add_argument("--sample", type=int, default=0, help="ids to print per bucket")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if args.path:
        path = Path(args.path)
    else:
        if not DEFAULT_DIR.is_dir():
            raise SystemExit("failure_taxonomy: %s missing; pass a path" % DEFAULT_DIR)
        found = sorted(DEFAULT_DIR.rglob("*.json"), key=lambda f: f.stat().st_mtime)
        if not found:
            raise SystemExit("failure_taxonomy: no *.json under %s; pass a path" % DEFAULT_DIR)
        path = found[-1]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit("failure_taxonomy: %s is not JSON: %s" % (path, exc)) from exc
    result = taxonomy(load_rows(payload))
    result["file"] = str(path)
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    print("file: %s" % path)
    print("rows: %d  failed: %d  rows without valid: %d" % (
        result["rows"], result["failed"], result["rows_without_valid"]))
    for bucket in BUCKETS:
        n = result["buckets"].get(bucket)
        if n:
            print("  %-22s %5d  %s" % (bucket, n, json.dumps(
                result["error_types"][bucket])))
            for sid in result["samples"][bucket][:args.sample]:
                print("      %s" % sid)
    if result["cannot_tell_apart"]:
        print("cannot be told apart from this file:")
        for note in result["cannot_tell_apart"]:
            print("  - %s" % note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
