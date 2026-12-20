#!/usr/bin/env python3
"""Aggregate grammartree traces: branchpoint/frontier statistics and the
tree-verify economics (rows, accepted bytes, projected speedup from the
measured row-scale curve).

Usage:
  python3 analyze_traces.py trace.jsonl [tree.jsonl] [rowscale.csv] [dfa_states.json]

All inputs are real decoder output on real BFCL prompts under the shipped
canonical grammar. The projection uses the measured n-row call cost: it is a
cost model over measured rows, not a measured tree-masked forward (the decoder
has no tree attention mask).
"""
import json
import sys
from collections import Counter


def load_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_states(path):
    rows = json.load(open(path))
    return {r["sid"]: r for r in rows}


def runs_of(seq, pred):
    """Maximal runs of consecutive items satisfying pred: [(start, len)]."""
    out = []
    i = 0
    while i < len(seq):
        if pred(seq[i]):
            j = i
            while j < len(seq) and pred(seq[j]):
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def trace_stats(rows, states):
    n_bytes = n_sweeps = n_branch = n_forced = 0
    fanout = Counter()
    branch_slot = Counter()
    for r in rows:
        n_sweeps += r["sweeps"]
        n_bytes += len(r["bytes"])
        for st, fo in zip(r["states"], r["fanout"]):
            if fo >= 2:
                n_branch += 1
                fanout[fo] += 1
                branch_slot["slot" if states[st]["slot"] else "literal"] += 1
            elif fo == 1:
                n_forced += 1
    # A forced run is one batched call; count runs from the recorded groups.
    run_groups = []
    for r in rows:
        for _start, length in runs_of(r["runlen"], lambda x: x > 0):
            run_groups.append(length)
    run_hist = Counter(run_groups)
    run_sweeps = len(run_groups)
    return {
        "decodes": len(rows),
        "emitted_bytes": n_bytes,
        "sweeps": n_sweeps,
        "branch_bytes": n_branch,
        "branch_frac_of_bytes": round(n_branch / max(1, n_bytes), 4),
        "branch_frac_of_sweeps": round(n_branch / max(1, n_sweeps), 4),
        "branch_slot_vs_literal": dict(branch_slot),
        "forced_bytes": n_forced,
        "forced_runs": run_sweeps,
        "forced_run_len_hist": {str(k): v for k, v in sorted(run_hist.items())},
        "mean_forced_run": round(
            sum(k * v for k, v in run_hist.items()) / max(1, run_sweeps), 2),
        "branch_fanout_hist": {str(k): v for k, v in sorted(fanout.items())},
        "branch_fanout_mean": round(
            sum(k * v for k, v in fanout.items()) / max(1, sum(fanout.values())), 3),
        "mean_bytes_per_sweep": round(n_bytes / max(1, n_sweeps), 3),
    }


def interp(t, n):
    if n in t:
        return t[n]
    ks = sorted(t)
    if not ks:
        return 0.0
    if n <= ks[0]:
        return t[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if a <= n <= b:
            f = (n - a) / (b - a)
            return t[a] + f * (t[b] - t[a])
    a, b = ks[-2], ks[-1]
    return t[b] + (n - b) * (t[b] - t[a]) / (b - a)


def baseline_calls(states_seq, fanout_of, term_of):
    """Calls the current batched-forced loop makes for this byte sequence:
    one call per branch byte, one call per maximal forced run."""
    calls = []
    i = 0
    while i < len(states_seq):
        s = states_seq[i]
        fo = fanout_of[s]
        term = term_of[s]
        if fo == 1 and not term:
            j = i
            while j < len(states_seq) and fanout_of[states_seq[j]] == 1 \
                    and not term_of[states_seq[j]]:
                j += 1
            calls.append(j - i)
            i = j
        else:
            calls.append(1)
            i += 1
    return calls


def tree_stats(rows, rowscale, states):
    t = rowscale
    t1 = t.get(1, 1.0)
    acc = Counter()
    nodes = []
    fanouts = Counter()
    fallbacks = 0
    rows_per_byte = []
    proj_base = 0.0
    proj_tree = 0.0
    base_sweeps = tree_sweeps = 0
    parity = 0
    fanout_of = {sid: r["fanout"] for sid, r in states.items()}
    term_of = {sid: r["term"] for sid, r in states.items()}
    for r in rows:
        parity += 1 if r["parity"] else 0
        base_sweeps += r["base_sweeps"]
        tree_sweeps += r["tree_sweeps"]
        # Baseline cost of emitting the tree's own byte sequence.
        calls = baseline_calls(r["tree_states"], fanout_of, term_of)
        proj_base += sum(interp(t, n) for n in calls)
        # Tree cost: one n-row call per event plus forced-run calls outside
        # the trees.
        run_cost = 0.0
        for _start, length in runs_of(
                [rl for rl in r.get("tree_runlen", [])], lambda x: x > 0):
            pass
        for e in r["events"]:
            acc[e["accepted"]] += 1
            nodes.append(e["nodes"])
            fanouts[e["fanout"]] += 1
            fallbacks += 1 if e["fallback"] else 0
            if e["accepted"] and e["nodes"]:
                rows_per_byte.append(e["nodes"] / e["accepted"])
            proj_tree += interp(t, e["nodes"]) if not e["fallback"] else t1
    # Forced runs outside trees are already inside the event stream's sweep
    # count; charge them at their recorded row cost.
    for r in rows:
        for _start, length in runs_of(r.get("tree_runlen", []), lambda x: x > 0):
            proj_tree += interp(t, length)
    return {
        "decodes": len(rows),
        "parity": "%d/%d" % (parity, len(rows)),
        "base_sweeps": base_sweeps,
        "tree_sweeps": tree_sweeps,
        "events": len(nodes),
        "fallbacks": fallbacks,
        "accepted_hist": {str(k): v for k, v in sorted(acc.items())},
        "mean_accepted": round(sum(k * v for k, v in acc.items()) / max(1, len(nodes)), 3),
        "mean_nodes": round(sum(nodes) / max(1, len(nodes)), 2),
        "mean_rows_per_accepted_byte": round(
            sum(rows_per_byte) / max(1, len(rows_per_byte)), 3),
        "event_fanout_hist": {str(k): v for k, v in sorted(fanouts.items())},
        "projected_base_ms": round(proj_base, 2),
        "projected_tree_ms": round(proj_tree, 2),
        "projected_speedup": round(proj_base / proj_tree, 3) if proj_tree else None,
        "rowscale_ms": {str(k): v for k, v in sorted(t.items())},
        "actual_tree_cpu_s": round(sum(r["time_tree_s"] for r in rows), 3),
    }


def main():
    trace = load_jsonl(sys.argv[1])
    states = load_states(sys.argv[4]) if len(sys.argv) > 4 else {
        sid: {"sid": sid, "slot": False, "fanout": 0, "term": False}
        for r in trace for sid in r["states"]}
    print(json.dumps({"trace": trace_stats(trace, states)}, indent=2))
    if len(sys.argv) > 2 and sys.argv[2].endswith(".jsonl"):
        rows = load_jsonl(sys.argv[2])
        rowscale = {}
        if len(sys.argv) > 3:
            with open(sys.argv[3]) as fh:
                next(fh)
                for line in fh:
                    p = line.strip().split(",")
                    rowscale[int(p[0])] = float(p[1])
        print(json.dumps({"tree": tree_stats(rows, rowscale, states)}, indent=2))


if __name__ == "__main__":
    main()
