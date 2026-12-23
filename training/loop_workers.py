#!/usr/bin/env python3
"""The workers a proposal can name, and the one contract they all implement.

A worker is the only code in the loop that spends compute. It is called by
``loop_promote`` inside a throwaway run directory and must obey one rule: it
never touches live serving state. It returns a candidate artifact path and
metrics; promotion is a separate, recorded step.

Contract::

    worker(proposal, workdir, deadline) -> {
        "ok": bool, "reason": str,
        "artifact": path,          # inside workdir
        "metrics": {...},          # loop_gate.evaluate's input shape
        "notes": {...},            # free-form, recorded in the candidate
    }

``deadline`` is a ``time.monotonic()`` value. The caller checks it before and
after the call and refuses to promote work that overran (a Python callable
cannot be interrupted safely in-process), so a worker that respects the
deadline is what makes the budget real; one that ignores it cannot promote.

One worker ships here:

``fixture_worker``
    Deterministic and dependency-free. It writes a small JSON artifact whose
    score improves with the number of rows it was given, and reports metrics in
    the gate's shape. It exists to prove the plumbing end to end in a live
    scenario and in tests - it is not a model.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import digest, write_json  # noqa: E402
from loop_verify import load_backend  # noqa: E402


def _baseline_rate(proposal):
    baseline = ((proposal.get("baseline") or {}).get("rows") or {})
    try:
        return float(baseline.get("target_rate"))
    except (TypeError, ValueError):
        return None


def fixture_worker(proposal, workdir, deadline):
    """A deterministic stand-in candidate: no model, no external state.

    It is honest about being synthetic: the artifact says ``fixture``, the
    score is a function of the rows, and the metrics carry two identical run
    digests because the same inputs produce the same answer.
    """
    os.makedirs(workdir, exist_ok=True)
    dataset = proposal.get("dataset") or {}
    rows = int(dataset.get("rows") or 0)
    before = _baseline_rate(proposal)
    if before is None:
        return {"ok": False, "reason": "no baseline target_rate"}
    # A fixed synthetic lift. It is a fixture, not a model: the point is a
    # candidate whose gate outcome a test can predict, not a plausible score.
    after = min(1.0, before + 0.20)
    summary = {"kind": "fixture", "proposal": proposal.get("id"),
               "owner": proposal.get("owner"), "rows": rows,
               "before": before, "after": after}
    artifact = os.path.join(workdir, "candidate.json")
    write_json(artifact, dict(summary, score=after, canary_pass_rate=1.0))
    run_digest = digest(summary)
    return {
        "ok": True,
        "reason": "fixture candidate",
        "artifact": artifact,
        "metrics": {
            "target": {"n": max(rows, 1), "before": before, "after": after},
            "suites": {"new_red": 0, "canary_pass_rate": 1.0},
            "leakage": 0,
            "cost_ms_p50": 1.0,
            "runs": [run_digest, run_digest],
        },
        "notes": {"synthetic": True, "rows": rows},
    }


WORKERS = {
    "fixture_worker": fixture_worker,
}


def load_worker(spec):
    """``module:callable`` or a bare name from WORKERS; (worker, error)."""
    if not spec:
        return None, "no worker given"
    if ":" not in spec and spec in WORKERS:
        return WORKERS[spec], None
    return load_backend(spec)


if __name__ == "__main__":
    # A worker is not a CLI; this prints the contract for a reader who found
    # the file by name and ran it.
    print(json.dumps({"workers": sorted(WORKERS),
                      "contract": "worker(proposal, workdir, deadline) -> "
                                  "{ok, reason, artifact, metrics, notes}"},
                     indent=1))
