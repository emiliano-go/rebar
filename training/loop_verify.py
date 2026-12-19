#!/usr/bin/env python3
"""Replay verification for mined failures: accept only what a replay accepts.

A failure row is a claim ("this turn was rejected"). Before it becomes training
or evaluation material, the loop replays it through a deterministic checker and
keeps the row only if the replay independently reaches the same place. The
default backend is the strictest local one available without a model: the
proposal must be exactly the expected repair, after the same normalisation the
evals use. A production doorman can be plugged in without editing this file:

    --backend core_py.routing:replay_something

The callable receives one row dict and returns either a bool, ``"accepted"``/
``"rejected"``, or ``{"accepted": bool, "reason": str}``. It is called twice;
two different answers are a determinism veto, not an average.
"""

import argparse
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import (  # noqa: E402
    SCHEMA_VERSION,
    digest,
    normalise_text,
    read_jsonl_safe,
)

ACCEPTED = "accepted"
REJECTED = "rejected"


def exact_replay(row):
    """The no-model backend: a repair must be exactly the expected text.

    It is deliberately unforgiving. A fuzzy replay without a verifier would
    accept a plausible rewrite that changes meaning, and every later stage
    would treat that as ground truth.
    """
    text = row.get("text") or ""
    expected = row.get("expected") or row.get("target") or ""
    proposal = row.get("proposal")
    if proposal is None:
        return {"accepted": False, "reason": "no_proposal"}
    if not expected:
        return {"accepted": False, "reason": "no_expected"}
    if normalise_text(proposal) != normalise_text(expected):
        return {"accepted": False, "reason": "proposal_differs_from_expected"}
    if normalise_text(proposal) == normalise_text(text):
        return {"accepted": False, "reason": "proposal_is_source"}
    return {"accepted": True, "reason": "exact_expected"}


def load_backend(spec):
    """Import ``module:callable``; a bad spec is a reported error, not a crash."""
    if not spec:
        return None, None
    if ":" not in spec:
        return None, "backend must be module:callable, got %r" % spec
    module_name, attr = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
        backend = getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        return None, str(exc)
    if not callable(backend):
        return None, "%s is not callable" % spec
    return backend, None


def _answer(result):
    if isinstance(result, bool):
        return result, "accepted" if result else "rejected"
    if isinstance(result, str):
        return result == ACCEPTED, result
    if isinstance(result, dict):
        return bool(result.get("accepted")), str(result.get("reason") or "-")
    return False, "unusable replay answer: %r" % (result,)


def replay_row(row, backend=None):
    """Run one backend twice and return the evidence record.

    ``accepted`` is true only when both calls accept with the same answer. The
    record carries a digest of what the backend said so a gate can prove the
    decision it cites was the decision that ran.
    """
    backend = backend or exact_replay
    name = getattr(backend, "__name__", "backend")
    first = _answer(backend(row))
    second = _answer(backend(row))
    reason = first[1]
    accepted = first[0] and second[0]
    if first != second:
        accepted = False
        reason = "nondeterministic: %r vs %r" % (first, second)
    evidence = {
        "schema": SCHEMA_VERSION,
        "accepted": accepted,
        "reason": reason,
        "backend": name,
        "answers": [list(first), list(second)],
        "digest": digest([name, list(first), list(second)]),
    }
    return evidence


def verify_rows(rows, backend=None):
    """Split rows into accepted and rejected, attaching replay evidence."""
    accepted = []
    rejected = []
    for row in rows:
        evidence = replay_row(row, backend)
        out = dict(row)
        out["replay"] = evidence
        if evidence["accepted"]:
            out["verified_by"] = list(row.get("verified_by") or []) + [
                "replay:" + evidence["backend"]]
            accepted.append(out)
        else:
            out["quarantine_reason"] = evidence["reason"]
            rejected.append(out)
    return accepted, rejected


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True, help="JSONL of failure rows")
    ap.add_argument("--backend", default="", help="module:callable replay")
    ap.add_argument("--out", default="", help="write accepted rows here")
    ap.add_argument("--rejects", default="", help="write rejected rows here")
    args = ap.parse_args(argv)

    rows, problems = read_jsonl_safe(args.rows)
    backend, error = load_backend(args.backend)
    report = {"rows": len(rows), "problems": problems,
              "backend": args.backend or "exact_replay"}
    if error:
        print(json.dumps({**report, "error": error}, indent=1, sort_keys=True))
        return 2
    accepted, rejected = verify_rows(rows, backend)
    report["accepted"] = len(accepted)
    report["rejected"] = len(rejected)
    report["reject_reasons"] = {}
    for row in rejected:
        reason = row["quarantine_reason"]
        report["reject_reasons"][reason] = report["reject_reasons"].get(reason, 0) + 1
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        from loop_schema import append_jsonl
        append_jsonl(args.out, accepted)
        report["accepted_path"] = args.out
    if args.rejects:
        from loop_schema import append_jsonl
        append_jsonl(args.rejects, rejected)
        report["rejected_path"] = args.rejects
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
