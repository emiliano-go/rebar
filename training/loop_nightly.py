#!/usr/bin/env python3
"""Empty-safe nightly driver: observe, mine, freeze a split, write a report.

Phase 1's sleep job is consolidation, not promotion. It runs the three stages
that are safe to run unattended and writes one report with what it did and what
it skipped:

    observe  read whatever sources are configured (capture is often unset)
    mine     dedupe, replay-verify, leak-check, split
    freeze   if no epoch manifest exists yet, freeze one from the curated set

The budget is checked *between* phases. A phase that starts gets to finish;
the next one does not start when the cap is spent, and the job exits 3 with the
report saying which phases did not run. That is the difference between a
partial night and a failed one, and a scheduler needs to tell them apart.

Usage:
    python training/loop_nightly.py --root /var/tmp/rsi-loop-stage/root \
        --budget-seconds 7200 --capture /path/capture.jsonl
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import (  # noqa: E402
    EXIT_BUDGET,
    EXIT_NAMES,
    EXIT_PASS,
    EXIT_UNREADABLE,
    SCHEMA_VERSION,
    append_jsonl,
    ensure_root,
    loop_root,
    now_iso,
    read_jsonl_safe,
    utc_day,
    write_json,
)
from loop_events import collect  # noqa: E402
from loop_mine import run as mine_run  # noqa: E402
from loop_splits import freeze, load_manifest  # noqa: E402
from loop_verify import load_backend  # noqa: E402

PHASES = ("observe", "mine", "freeze")


def run(root, budget_s=7200, now=None, capture=None, measured=None,
        ledger=None, summaries=None, verify=None, salt="", epoch=1,
        consent=False, backend=None):
    """Run the night. Returns ``(exit_code, report)``; never raises for data."""
    started = time.monotonic()
    root = os.path.abspath(root)
    report = {
        "schema": SCHEMA_VERSION,
        "at": now_iso(now),
        "root": root,
        "budget_seconds": budget_s,
        "phases": {},
        "skipped": [],
        "exit": EXIT_PASS,
    }

    def spent():
        return round(time.monotonic() - started, 3)

    def budget_left():
        # Zero means no time left, not unlimited: a cap of zero that ran the
        # whole night would be the one budget bug worth never having.
        return spent() < budget_s

    try:
        ensure_root(root)
    except Exception as exc:
        report["exit"] = EXIT_UNREADABLE
        report["verdict"] = EXIT_NAMES[EXIT_UNREADABLE]
        report["error"] = str(exc)
        return EXIT_UNREADABLE, report

    # -- observe -----------------------------------------------------------
    if not budget_left():
        report["skipped"].extend(PHASES)
    else:
        observed = collect(capture, measured, ledger, summaries, verify, salt)
        day = utc_day(now)
        events_path = os.path.join(root, "events", day + ".jsonl")
        # The event stream is append-only but a night may be retried (a
        # scheduler tick after a partial run, a crash restart). Event ids are
        # content-derived, so appending an id already in the file is pure
        # duplication: it grows the tree every retry and teaches the miner
        # nothing. Only ids the day does not already hold are appended.
        known = {row.get("id") for row in read_jsonl_safe(events_path)[0]
                 if isinstance(row, dict)}
        fresh = [e for e in observed["events"] if e.get("id") not in known]
        if fresh:
            append_jsonl(events_path, fresh)
        report["phases"]["observe"] = {
            "events": len(fresh),
            "events_already_recorded": len(observed["events"]) - len(fresh),
            "sources": observed["sources"],
            "problems": len(observed["problems"]),
            "seconds": spent(),
        }
        report["problems"] = observed["problems"][:20]

    # -- mine --------------------------------------------------------------
    if "observe" not in report["skipped"] and budget_left():
        mined = mine_run(root, capture, None, backend, epoch, consent, salt, now)
        report["phases"]["mine"] = {
            "mined": mined["mined"], "curated": mined["curated"],
            "quarantined": mined["quarantined"],
            "by_verdict": mined["by_verdict"], "seconds": spent(),
        }
    elif "mine" not in report["skipped"]:
        report["skipped"].append("mine")

    # -- freeze ------------------------------------------------------------
    manifest_path = os.path.join(root, "splits", "epoch-%d.json" % epoch)
    if "mine" not in report["skipped"] and budget_left():
        if os.path.exists(manifest_path):
            report["phases"]["freeze"] = {
                "status": "already frozen", "manifest": manifest_path,
                "seconds": spent(),
            }
            load_manifest(manifest_path)
        else:
            curated_path = os.path.join(root, "failures",
                                        "curated-%s.jsonl" % utc_day(now))
            rows, _ = read_jsonl_safe(curated_path)
            if not rows:
                report["phases"]["freeze"] = {
                    "status": "no curated rows", "seconds": spent()}
            else:
                path, manifest = freeze(rows, epoch, root, now=now)
                report["phases"]["freeze"] = {
                    "status": "frozen", "manifest": path,
                    "rows": manifest["rows"], "sha256": manifest["sha256"],
                    "seconds": spent(),
                }
    elif "freeze" not in report["skipped"]:
        report["skipped"].append("freeze")

    if report["skipped"]:
        report["exit"] = EXIT_BUDGET
    report["verdict"] = EXIT_NAMES[report["exit"]]
    report["seconds"] = spent()
    write_json(os.path.join(root, "reports", "nightly-%s.json" % utc_day(now)),
               report)
    return report["exit"], report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="")
    ap.add_argument("--budget-seconds", type=float, default=7200)
    ap.add_argument("--capture", default=os.environ.get("REBAR_CAPTURE", ""))
    ap.add_argument("--measured", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--summaries", default="")
    ap.add_argument("--verify", default="")
    ap.add_argument("--salt", default=os.environ.get("REBAR_LOOP_SALT", ""))
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--consent", action="store_true",
                    default=os.environ.get("REBAR_LOOP_CONSENT") == "dataset")
    ap.add_argument("--backend", default="",
                    help="module:callable replay verifier (default: exact "
                         "replay, which needs an expected target)")
    args = ap.parse_args(argv)
    backend, error = load_backend(args.backend)
    if error:
        print(json.dumps({"error": error}))
        return 2
    code, report = run(
        args.root or loop_root(), args.budget_seconds, None, args.capture,
        args.measured, args.ledger, args.summaries, args.verify, args.salt,
        args.epoch, args.consent, backend)
    print(json.dumps(report, indent=1, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
