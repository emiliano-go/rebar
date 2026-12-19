#!/usr/bin/env python
"""Regression suite for the autonomous half: propose, promote, monitor.

    .venv/bin/python training/loop_autonomy_test.py

The contract under test is the one a live loop depends on:

- one tenant per proposal, one proposal in flight per tenant, write-once ids
- a worker runs in a throwaway directory and never touches serving state
- a passing gate is required to promote; a veto keeps the incumbent
- the serving pointer keeps a rollback target and every move is history
- post-promotion monitoring can undo a promotion (two unhealthy checks)
- a crashed promoter resumes; a held lock makes the second caller skip
- the lineage chain proposal -> data -> metric -> decision -> artifact exists
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_promote as P  # noqa: E402
import loop_propose as PR  # noqa: E402
import loop_splits as SP  # noqa: E402

try:
    import fcntl
except ImportError:                     # pragma: no cover - non-POSIX
    fcntl = None

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


def owner_of(name):
    from loop_schema import owner_hash, utc_day
    return owner_hash(name, "s"), utc_day()


def write_rows(root, owner, day, count=40):
    """Curated rows for one owner, spread over enough templates to split."""
    from loop_schema import append_jsonl
    rows = []
    for i in range(count):
        rows.append({
            "schema": 1,
            "id": "cur-%s-%03d" % (owner.split(":")[-1][:8], i),
            "from": "fail-%d" % i,
            "text": "mark item %d as bought" % i,
            "expected": "mark item %d as bought" % i,
            "template": "mark item {%d} as bought" % i,
            "split": "dev",
            "split_key": "skeleton:mark item {%d} as bought|owner:%s"
                         % (i, owner),
            "epoch": 1,
            "verified_by": ["replay:capture_replay"],
            "replay_digest": "d" * 64,
            "leak_check": {"train_rows": 0, "overlap": 0},
            "privacy": {"owner_hash": owner, "redacted": [],
                        "consent": "template-only"},
            "source": {"path": "capture.jsonl", "line": i},
        })
    path = os.path.join(root, "failures",
                        "curated-%s-%s.jsonl" % (day, owner.split(":")[-1][:16]))
    append_jsonl(path, rows)
    return rows


def main():
    root = tempfile.mkdtemp(prefix="loop-autonomy-")
    try:
        loop = os.path.join(root, "loop")
        alice, day = owner_of("alice")
        bob, _ = owner_of("bob")
        carol, _ = owner_of("carol")
        rows = []
        rows += write_rows(loop, alice, day)
        rows += write_rows(loop, bob, day)
        rows += write_rows(loop, carol, day)
        manifest_path, manifest = SP.freeze(rows, 1, loop)
        owners = SP.manifest_owners(loop, 1)
        check("the manifest keeps owners apart",
              {alice, bob, carol} <= set(owners), owners)
        counts = manifest["rows"]
        check("the frozen epoch has an eval and a train split",
              counts["heldout"] > 0 and counts["dev"] > 0, counts)

        for name in (alice, bob):
            json.dump({"target_rate": 0.1, "canary_pass_rate": 1.0},
                      open(os.path.join(loop, "baselines",
                                        name + ".json"), "w"))
        # carol's pin is unreachable, so her candidate must be vetoed, not
        # promoted on a lucky metric.
        json.dump({"target_rate": 0.99, "canary_pass_rate": 1.0},
                  open(os.path.join(loop, "baselines", carol + ".json"), "w"))
        gate_config = {"target": {"min_n": 3}}

        # -- propose --------------------------------------------------
        report = PR.propose(loop, epoch=1, worker="fixture_worker",
                            budget_seconds=60, gate_config=gate_config,
                            max_proposals=3)
        check("one proposal per owner with rows",
              len(report["proposed"]) == 3, report)
        proposals = [json.load(open(os.path.join(loop, "proposals",
                                                 pid + ".json")))
                     for pid in report["proposed"]]
        check("each proposal names one owner",
              {p["owner"] for p in proposals} == {alice, bob, carol},
              [p["owner"] for p in proposals])
        check("each proposal's dataset is its owner's rows",
              all(p["dataset"]["rows"] == 40 for p in proposals),
              [p["dataset"]["rows"] for p in proposals])
        check("the proposal cites the frozen manifest",
              all(p["split"]["sha256"] == manifest["sha256"]
                  for p in proposals))
        again = PR.propose(loop, epoch=1, worker="fixture_worker",
                           budget_seconds=60, gate_config=gate_config,
                           max_proposals=3)
        check("a pending proposal blocks another for the same owner",
              not again["proposed"] and all(
                  s["reason"] in ("proposal already pending",
                                  "dataset already proposed",
                                  "proposal already written")
                  and s.get("status", "proposed") == "proposed"
                  for s in again["skipped"]), again)
        # A baseline for one owner is not a baseline for another.
        missing = PR.propose(loop, epoch=1, worker="fixture_worker",
                             baseline=os.path.join(root, "nope.json"),
                             gate_config=gate_config, max_proposals=1)
        check("a missing baseline writes nothing and says so",
              not missing["proposed"], missing)

        # -- one leader ----------------------------------------------
        if fcntl is not None:
            holder = open(os.path.join(loop, P.LOCK_NAME), "a+")
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                locked = P.promote(loop, budget_seconds=60)
            finally:
                fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
                holder.close()
            check("a second promoter skips while the lock is held",
                  locked["action"] == "skipped" and locked["reason"] == "locked",
                  locked)
        else:                              # pragma: no cover
            check("a second promoter skips while the lock is held", True,
                  "no fcntl")

        # -- a crash is resumed --------------------------------------
        by_owner = {json.load(open(os.path.join(loop, "proposals",
                                                pid + ".json")))["owner"]: pid
                    for pid in report["proposed"]}
        alice_prop, bob_prop, carol_prop = (by_owner[alice], by_owner[bob],
                                           by_owner[carol])
        P.save_state(loop, {"running": True, "pid": 999999, "stage": "gate",
                            "proposal": alice_prop,
                            "consecutive_failures": 0})
        run1 = P.promote(loop, alice_prop, budget_seconds=60,
                         auto_promote=True)
        check("a crashed promoter resumes instead of wedging",
              run1.get("crash_recovered") is True and run1["action"] == "ran",
              run1)
        check("the first run promoted on a passing gate",
              run1["exit"] == 0 and run1["promoted"] is True, run1)
        pointer = P.load_serving(loop)
        check("the serving pointer has a rollback target",
              pointer and pointer.get("previous", {}).get("artifact"), pointer)
        run_bob = P.promote(loop, bob_prop, budget_seconds=60,
                           auto_promote=True)
        check("the second passing candidate promotes too",
              run_bob["promoted"] is True, run_bob)
        check("the rollback target chains to the first promotion",
              (P.load_serving(loop).get("previous") or {}).get("candidate")
              == run1["candidate"], P.load_serving(loop))

        # -- veto keeps the incumbent --------------------------------
        run_carol = P.promote(loop, carol_prop, budget_seconds=60,
                             auto_promote=True)
        check("the unreachable baseline vetoes instead of promoting",
              run_carol["exit"] == 1 and run_carol["promoted"] is False,
              run_carol)
        check("a veto writes a decision and promotes nothing",
              os.path.exists(os.path.join(
                  loop, "decisions", carol_prop + ".json"))
              and P.load_serving(loop)["candidate"] == run_bob["candidate"],
              P.load_serving(loop))
        nothing = P.promote(loop, budget_seconds=60, auto_promote=True)
        check("an empty queue is a calm skip",
              nothing["action"] == "skipped", nothing)

        # -- lineage -------------------------------------------------
        lineage = [json.loads(line) for line in open(os.path.join(
            loop, "reports", "lineage.jsonl")) if line.strip()]
        kinds = {row["event"] for row in lineage}
        check("lineage links proposal, measurement, decision and promotion",
              {"proposed", "measured", "decided", "promoted"} <= kinds, kinds)
        decision = json.load(open(os.path.join(
            loop, "decisions", run1["proposal"] + ".json")))
        candidate = json.load(open(os.path.join(
            loop, "candidates", run1["candidate"] + ".json")))
        check("the decision cites the metrics it judged",
              decision["gate"]["metrics_digest"]
              == candidate["metrics_digest"],
              (decision["gate"].get("metrics_digest"),
               candidate.get("metrics_digest")))
        check("the candidate cites its dataset and artifact",
              candidate["dataset_digest"] and candidate["artifact"]["sha256"],
              candidate)

        # -- post-promotion monitoring can undo a promotion ----------
        promoted = P.load_serving(loop)
        artifact = promoted["artifact"]
        blob = json.load(open(artifact))
        blob["score"] = 0.0                    # the canary collapses
        json.dump(blob, open(artifact, "w"))
        promoted["monitor"] = {"required": 3, "checks": 0, "unhealthy": 0,
                               "status": "pending"}
        P.save_serving(loop, promoted)
        before = promoted["artifact"]
        previous = (promoted.get("previous") or {}).get("artifact")
        first_check = P.monitor(loop)
        second_check = P.monitor(loop)
        check("one unhealthy check is not enough to roll back",
              first_check["rolled_back"] is False
              and first_check["status"] == "unhealthy", first_check)
        check("two unhealthy checks roll the promotion back",
              second_check["rolled_back"] is True, second_check)
        check("serving is the previous artifact again",
              P.load_serving(loop)["artifact"] == previous,
              (P.load_serving(loop)["artifact"], previous, before))
        alerts = [json.loads(line) for line in open(os.path.join(
            loop, "reports", "alerts.jsonl")) if line.strip()]
        check("the rollback raised a critical alert",
              any(row["severity"] == "critical"
                  and row["kind"] == "post-promotion-rollback"
                  for row in alerts), alerts)
        health = [json.loads(line) for line in open(os.path.join(
            loop, "reports", "health.jsonl")) if line.strip()]
        check("health checks are journaled", len(health) >= 2, health)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
