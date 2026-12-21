#!/usr/bin/env python3
"""Delta-maintained answer views (DMAV) probe.

A memory ledger receives insert / update / delete (revoke) operations. Answer
views (count, sum, distinct count) are maintained by applying the delta, not by
re-reading the history. After every operation the maintained view is compared
with a batch recomputation. Versioned queries replay deltas from a snapshot and
are compared with the batch state at that version.

CPU only, stdlib. Writes deltaview-probe.json.
"""
import json
import random
from collections import Counter
from pathlib import Path

OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/deltaview-probe.json")


def main():
    rng = random.Random(0)
    events = {}
    n = 0
    total = 0
    distinct = Counter()
    log = []          # (seq, op, id, old, new)
    snapshots = {0: ({}, 0, 0, Counter())}
    mismatches = 0
    maintained_updates = 0
    batch_work = 0
    next_id = 0
    for seq in range(1, 20001):
        alive = list(events)
        r = rng.random()
        if not alive or (r < .55 and next_id < 4000):
            eid, v = next_id, rng.randint(0, 50); next_id += 1
            events[eid] = v; n += 1; total += v; distinct[v] += 1
            log.append((seq, "insert", eid, None, v)); maintained_updates += 3
        elif r < .80:
            eid = rng.choice(alive); old = events[eid]; v = rng.randint(0, 50)
            events[eid] = v; total += v - old; distinct[old] -= 1; distinct[v] += 1
            if distinct[old] == 0: del distinct[old]
            log.append((seq, "update", eid, old, v)); maintained_updates += 3
        else:
            eid = rng.choice(alive); old = events.pop(eid); n -= 1; total -= old; distinct[old] -= 1
            if distinct[old] == 0: del distinct[old]
            log.append((seq, "delete", eid, old, None)); maintained_updates += 3
        batch_work += len(events)
        bn, bt, bd = len(events), sum(events.values()), Counter(events.values())
        if (n, total, dict(distinct)) != (bn, bt, dict(bd)):
            mismatches += 1
            if mismatches < 5:
                print("MISMATCH", seq, (n, total, dict(distinct)), (bn, bt, dict(bd)))
        if seq % 1000 == 0:
            snapshots[seq] = (dict(events), n, total, Counter(distinct))
    # versioned queries replay from the nearest snapshot
    version_mismatches = 0
    for _ in range(200):
        t = rng.randint(1, 20000)
        snap = max(k for k in snapshots if k <= t)
        ev, vn, vt, vd = snapshots[snap][0].copy(), snapshots[snap][1], snapshots[snap][2], Counter(snapshots[snap][3])
        for seq, op, eid, old, new in log:
            if seq <= snap or seq > t:
                continue
            if op == "insert":
                ev[eid] = new; vn += 1; vt += new; vd[new] += 1
            elif op == "update":
                ev[eid] = new; vt += new - old; vd[old] -= 1; vd[new] += 1
                if vd[old] == 0: del vd[old]
            else:
                del ev[eid]; vn -= 1; vt -= old; vd[old] -= 1
                if vd[old] == 0: del vd[old]
        # batch at t
        hist = {}
        for seq, op, eid, old, new in log:
            if seq > t: break
            if op in ("insert", "update"): hist[eid] = new
            else: hist.pop(eid, None)
        if (vn, vt, dict(vd)) != (len(hist), sum(hist.values()), dict(Counter(hist.values()))):
            version_mismatches += 1
    res = {"ops": 20000, "mismatches": mismatches, "version_queries": 200,
           "version_mismatches": version_mismatches,
           "maintained_updates": maintained_updates, "batch_work": batch_work,
           "work_ratio_batch_over_maintained": round(batch_work / maintained_updates, 2),
           "final_events": len(events), "final_count": n, "final_sum": total,
           "final_distinct": len(distinct)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
