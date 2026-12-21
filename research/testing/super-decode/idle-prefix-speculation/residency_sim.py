#!/usr/bin/env python3
"""Finding 20: cache residency, cold resume and the idle-time speculation gate
on saved multi-turn agent/DSH traces.

Replays DSH session traces (same prompt reconstruction as measure_hit_rate.py),
then runs a time-ordered, entry-level LRU prefix-cache simulation over every
model call of every session. Entry-level LRU (one snapshot per session, pages
shared by prefix entries) is the model of the shipped Rebar PrefixCache, which
is an entry-level LRU over refcounted pages.

Measured per configuration:
  * residency at arrival: prompt bytes still cached when a call arrives;
  * cold resume: calls where the previous call's prefix is no longer fully
    resident (the session must re-prefill a prefix it already paid for);
  * evictions and resident bytes;
  * speculative prefill: extend the resident prefix with the predicted next
    blocks during the idle gap. Policies:
      early  insert right after the call (may be evicted before the next one)
      late   insert at the end of the gap, modelling continuous idle work that
             leaves the prefix hot at arrival (ungated)
      gated  late, but only when the queue was empty for most of the gap
    Saved bytes = hit with speculation - hit without; waste = inserted - saved.
  * queue-empty gate: over every idle window, the fraction of time no other
    request is in flight.

Usage:
  TMPDIR=/data/agent-work/tmp .venv/bin/python \
    research/testing/super-decode/idle-prefix-speculation/residency_sim.py \
    --block-bytes 1024 --caps-mb 16,64,256,1024 \
    --out research/testing/super-decode/idle-prefix-speculation/residency.json
"""
import argparse
import bisect
import collections
import heapq
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_hit_rate as m  # noqa: E402

SESSIONS_ROOT = os.path.expanduser("~/.dsh/sessions")
BLOCK = 1024


def collect_one(job):
    path, block_bytes = job
    sid = os.path.basename(os.path.dirname(path))
    reqs = []

    def cb(rec):
        reqs.append({
            "time": rec["time"], "start": rec["start_time"],
            "k": rec["block_k"], "len": rec["len"],
            "header_len": rec["header_len"],
            "next_len": rec["next_len"], "blocks": rec["block_list"],
            "hit_env": rec["hits"]["assistant+env"],
            "hit_result": rec["hits"]["assistant+result"],
            "hit_stale": rec["hits"]["stale"],
            "epoch": rec["block_epoch"],
        })

    try:
        m.SessionReplay(path, cb, block_bytes=block_bytes).run()
    except Exception as ex:  # noqa: BLE001 - one bad trace must not stop the sweep
        print("warn: %s: %s" % (path, ex), file=sys.stderr)
        return None
    return (sid, reqs) if len(reqs) >= 2 else None


def collect(files, block_bytes, jobs):
    sessions = {}
    if jobs <= 1:
        for f in files:
            r = collect_one((f, block_bytes))
            if r:
                sessions[r[0]] = r[1]
        return sessions
    import multiprocessing as mp
    with mp.Pool(jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(collect_one,
                                                 [(f, block_bytes) for f in files],
                                                 chunksize=1)):
            if r:
                sessions[r[0]] = r[1]
            if (i + 1) % 200 == 0:
                print("replayed %d/%d" % (i + 1, len(files)), file=sys.stderr)
    return sessions


def gap_gate(sessions):
    """(sid, i) -> fraction of the idle window after call i with no other
    request in flight, plus global idle-time totals.

    Exact via the union of all in-flight intervals and prefix sums.
    """
    intervals = []
    windows = []
    for sid, reqs in sessions.items():
        for i, r in enumerate(reqs):
            start = r["start"] if r["start"] is not None else r["time"] - 1
            if r["time"] > start:
                intervals.append((start, r["time"]))
            if i + 1 < len(reqs) and reqs[i + 1]["start"] is not None \
                    and reqs[i + 1]["start"] > r["time"]:
                windows.append((r["time"], reqs[i + 1]["start"], sid, i))
    intervals.sort()
    busy = []
    for s, e in intervals:
        if busy and s <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], e)
        else:
            busy.append([s, e])
    starts = [b[0] for b in busy]
    ends = [b[1] for b in busy]
    pref = [0.0]
    for s, e in busy:
        pref.append(pref[-1] + (e - s))

    def busy_overlap(a, b):
        i0 = bisect.bisect_right(ends, a)
        i1 = bisect.bisect_left(starts, b)
        if i0 >= i1:
            return 0.0
        total = pref[i1] - pref[i0]
        total -= max(0.0, a - busy[i0][0])
        total -= max(0.0, busy[i1 - 1][1] - b)
        return max(0.0, total)

    gate = {}
    empty_s = busy_s = 0.0
    for ws, we, sid, i in windows:
        total = we - ws
        ov = min(total, busy_overlap(ws, we))
        gate[(sid, i)] = (total - ov) / total if total > 0 else 0.0
        empty_s += (total - ov) / 1000.0
        busy_s += ov / 1000.0
    return gate, {"idle_s_total": empty_s + busy_s,
                  "idle_s_queue_empty": empty_s,
                  "idle_s_queue_busy": busy_s,
                  "queue_empty_fraction": (empty_s / (empty_s + busy_s)
                                           if empty_s + busy_s else None)}


def simulate(sessions, arrivals, capacity_bytes, policy, gate):
    """Exact block-chain LRU prefix cache over the global call timeline.

    Blocks are content-addressed (hash of prefix block), so identical prefixes
    of different sessions share residency. Eviction is LRU by last touch via
    an OrderedDict (O(1) per block). Speculative blocks are inserted during
    the idle gap and counted as used only if the next call walks over them.
    """
    cap = max(1, capacity_bytes // BLOCK)
    cache = collections.OrderedDict()   # block -> [is_spec, used]
    st = collections.defaultdict(float)
    prefill = []

    def put(b, spec):
        tag = cache.get(b)
        if tag is not None:
            cache.move_to_end(b)
            return
        cache[b] = [spec, 0]
        if spec:
            st["spec_inserted_bytes"] += BLOCK
        while len(cache) > cap:
            _, old = cache.popitem(last=False)
            st["evicted_bytes"] += BLOCK
            st["evictions"] += 1
            if old[0] and not old[1]:
                st["spec_evicted_unused_bytes"] += BLOCK

    for time, sid, i in arrivals:
        r = sessions[sid][i]
        blocks = r["blocks"]
        k = r["k"]
        full_len = r["header_len"] + r["len"]
        if policy in ("late", "gated") and i > 0:
            prev = sessions[sid][i - 1]
            if prev["epoch"] == r["epoch"] and \
                    (policy == "late" or gate.get((sid, i - 1), 0.0) >= 0.5):
                spec_k = min(k, (prev["header_len"] + prev["hit_env"]) // BLOCK)
                for b in blocks[:spec_k]:
                    if b not in cache:
                        put(b, True)
        j = 0
        while j < k:
            b = blocks[j]
            tag = cache.get(b)
            if tag is None:
                break
            if tag[0] and not tag[1]:
                tag[1] = 1
                st["spec_used_bytes"] += BLOCK
            cache.move_to_end(b)
            j += 1
        hit = min(j * BLOCK, full_len)
        st["arrivals"] += 1
        st["prompt_bytes"] += full_len
        st["hit_bytes"] += hit
        if i > 0:
            st["resume_calls"] += 1
            prev = sessions[sid][i - 1]
            if prev["epoch"] == r["epoch"] and hit < min(prev["k"], k) * BLOCK:
                st["cold_calls"] += 1
            if hit == 0:
                st["cold_zero_calls"] += 1
        miss = max(0, full_len - hit)
        st["prefill_bytes"] += miss
        prefill.append(miss)
        for b in blocks[j:k]:
            put(b, False)
        if policy == "early" and i + 1 < len(sessions[sid]):
            nxt = sessions[sid][i + 1]
            if nxt["epoch"] == r["epoch"]:
                spec_k = min(nxt["k"], (r["header_len"] + r["hit_env"]) // BLOCK)
                for b in nxt["blocks"][:spec_k]:
                    if b not in cache:
                        put(b, True)
    return st, prefill


def summarize(values):
    if not values:
        return None
    v = sorted(values)
    return {"n": len(v), "mean": statistics.fmean(v),
            "p50": v[len(v) // 2], "p99": v[int(0.99 * (len(v) - 1))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", default=SESSIONS_ROOT)
    ap.add_argument("--projects", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--block-bytes", type=int, default=1024)
    ap.add_argument("--caps-mb", default="16,64,256,1024")
    ap.add_argument("--policies", default="base,early,late,gated")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    global BLOCK
    BLOCK = args.block_bytes
    files = sorted(glob.glob(os.path.join(args.sessions_root, "*", "*",
                                         "session.v4.jsonl.zstd")))
    if args.projects:
        keep = tuple(args.projects.split(","))
        files = [f for f in files
                 if os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(keep)]
    if args.limit:
        files = files[:args.limit]

    sessions = collect(files, BLOCK, args.jobs)
    calls = sum(len(v) for v in sessions.values())
    print("sessions with >=2 calls: %d, calls: %d" % (len(sessions), calls),
          file=sys.stderr)
    arrivals = sorted((r["time"], sid, i)
                      for sid, reqs in sessions.items()
                      for i, r in enumerate(reqs))
    gate, gate_summary = gap_gate(sessions)
    print("queue gate: %s" % json.dumps(gate_summary), file=sys.stderr)

    rows = []
    proxies = {}
    base_prefill = {}
    for mb in [int(x) for x in args.caps_mb.split(",")]:
        for policy in args.policies.split(","):
            st, prefill = simulate(sessions, arrivals, mb << 20, policy, gate)
            if policy == "base":
                base_prefill[mb] = st["prefill_bytes"]
            saved = base_prefill.get(mb, st["prefill_bytes"]) - st["prefill_bytes"]
            row = {
                "cap_mb": mb, "policy": policy,
                "arrivals": int(st["arrivals"]),
                "residency": (st["hit_bytes"] / st["prompt_bytes"]
                              if st["prompt_bytes"] else None),
                "cold_resume_fraction": (st["cold_calls"] / st["resume_calls"]
                                         if st["resume_calls"] else None),
                "cold_zero_fraction": (st["cold_zero_calls"] / st["resume_calls"]
                                       if st["resume_calls"] else None),
                "evictions_per_call": (st["evictions"] / st["arrivals"]
                                       if st["arrivals"] else None),
                "prefill_bytes_per_call": (st["prefill_bytes"] / st["arrivals"]
                                           if st["arrivals"] else None),
                "prefill_saved_bytes": saved,
                "spec_inserted_bytes": st["spec_inserted_bytes"],
                "spec_waste_ratio": ((st["spec_inserted_bytes"] - saved) /
                                     st["spec_inserted_bytes"]
                                     if st["spec_inserted_bytes"] else None),
            }
            rows.append(row)
            proxies["%d/%s" % (mb, policy)] = summarize(prefill)
            print("cap %5d MB %-6s residency %.3f cold %.4f evict/call %.2f "
                  "prefill/call %.0f saved %.0f waste %s" %
                  (mb, policy, row["residency"] or 0,
                   row["cold_resume_fraction"] or 0,
                   row["evictions_per_call"] or 0,
                   row["prefill_bytes_per_call"] or 0, saved,
                   ("%.2f" % row["spec_waste_ratio"]
                    if row["spec_waste_ratio"] is not None else "-")),
                  file=sys.stderr)

    out = {"block_bytes": BLOCK, "sessions": len(sessions), "calls": calls,
           "queue_gate": gate_summary, "rows": rows,
           "prefill_bytes_ttft_proxy": proxies}
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
