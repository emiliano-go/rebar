#!/usr/bin/env python3
"""Replay verification for mined failures: accept only what a replay accepts.

A failure row is a claim ("this turn was rejected"). Before it becomes training
or evaluation material, the loop replays it through a deterministic checker and
keeps the row only if the replay independently reaches the same place. Two
backends ship here:

``exact_replay``
    The strictest local one available without a model: the proposal must be
    exactly the expected repair, after the same normalisation the evals use.
    It needs an expected target, which benchmark rows carry and live capture
    rows do not.

``capture_replay``
    The production doorman's own answer, as recorded by the engine when the
    turn happened: capture rows carry the proposal and the replay dict
    (``status``/``tool``/``action`` for an accepted repair, ``status: abstain``
    plus the reason for a rejected one). The verifier re-checks that the
    recorded outcome is internally consistent with the verdict instead of
    comparing prose to a benchmark answer - an accepted repair must have
    replayed to a real decision, and a rejected one must have replayed to an
    abstain. That is the engine's decision, not the benchmark's oracle.

``verify_rows`` picks per row when no backend is given: a row with an expected
target uses ``exact_replay``, a row with a recorded replay uses
``capture_replay``. A deployment can still plug in its own doorman without
editing this file:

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

#: A replay status that means the repaired turn reached a real decision. The
#: engine's status vocabulary is open (``core_py`` keeps growing it), so this
#: is a deny list of the two statuses that are *not* an outcome: nothing was
#: replayed, or the replay was refused before execution.
NO_OUTCOME_STATUSES = ("", "refused_pre_execution")

#: Verdicts whose recorded replay must be an abstain: the repair was tried and
#: the engine still could not answer. An accepted row is the opposite.
ABSTAIN_VERDICTS = ("rejected", "copy_rejected", "contract_rejected",
                    "cross_tool", "name_disagreement")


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


def capture_replay(row):
    """The production doorman's recorded answer for one captured turn.

    This is not an oracle comparison: it never looks at a benchmark target.
    It checks that the row carries a real repair and that the engine's own
    recorded replay outcome agrees with the verdict the row claims. A capture
    row that says "accepted" but replayed to an abstain, or one that says
    "rejected" but replayed into a record, is evidence of a bug in the
    recorder, and is quarantined rather than learned from.
    """
    text = row.get("text") or ""
    proposal = row.get("proposal")
    if not isinstance(proposal, str) or not proposal.strip():
        return {"accepted": False, "reason": "no_proposal"}
    if normalise_text(proposal) == normalise_text(text):
        return {"accepted": False, "reason": "proposal_is_source"}
    replay = row.get("replay")
    if not isinstance(replay, dict):
        return {"accepted": False, "reason": "no_recorded_replay"}
    status = str(replay.get("status") or "")
    if status in NO_OUTCOME_STATUSES:
        return {"accepted": False,
                "reason": "replay_%s" % (status or "missing")}
    verdict = str(row.get("verdict") or "unknown")
    if verdict == ACCEPTED:
        if status == "abstain":
            return {"accepted": False,
                    "reason": "accepted_row_replayed_abstain"}
        return {"accepted": True, "reason": "capture_replay:" + status}
    if verdict in ABSTAIN_VERDICTS:
        if status != "abstain":
            return {"accepted": False,
                    "reason": "rejected_row_replayed:" + status}
        return {"accepted": True, "reason": "capture_replay:abstain"}
    return {"accepted": False, "reason": "verdict_not_replayable:" + verdict}


def choose_backend(row):
    """The strictest backend a row's own evidence can support.

    An expected target is benchmark-grade evidence and exact replay is the
    stronger check, so it wins. Without one, a recorded production replay is
    the only honest check; without either, exact replay rejects the row with
    ``no_expected`` instead of accepting it on faith.
    """
    if row.get("expected") or row.get("target"):
        return exact_replay
    if isinstance(row.get("replay"), dict):
        return capture_replay
    return exact_replay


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
    backend = backend or choose_backend(row)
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
              "backend": args.backend or "auto:exact_replay|capture_replay"}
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
    report["backends"] = {}
    for row in accepted + rejected:
        name = (row.get("replay") or {}).get("backend", "?")
        report["backends"][name] = report["backends"].get(name, 0) + 1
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
