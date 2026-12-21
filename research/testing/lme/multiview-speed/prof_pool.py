#!/usr/bin/env python3
"""Paired wall/CPU profile of the real pooled LME path.

Runs the same cases at a chosen worker count and returns per-stage totals
inside each worker (MCP round trips plus the harness's own phases), so the
question "where do the 6 s per case go" is answered on the real pool instead
of a warm single-process replay.

Usage: python3 prof_pool.py --workers 8 --limit 24 --out runs/prof-8w.json
"""
import argparse
import collections
import json
import multiprocessing
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, REPO)

import longmemeval_run as L  # noqa: E402
import rebartools.mcp_client as M  # noqa: E402

STAGES = []


def _add(stage, seconds):
    STAGES.append((stage, seconds))


def _handle_kind(args):
    text = str((args or {}).get("text") or "")
    low = text.strip().lower()
    if text.startswith("remember"):
        return "handle:teach"
    if low in ("yes", "yes please", "ok", "okay", "confirm", "sure"):
        return "handle:confirm"
    return "handle:question"


def install():
    """Patch this process (a spawn child re-runs it at import)."""
    if getattr(M.Client, "_prof_patched", False):
        return
    M.Client._prof_patched = True
    orig_call = M.Client.call

    def call(self, name, arguments=None):
        t0 = time.perf_counter()
        try:
            return orig_call(self, name, arguments)
        finally:
            if name == "rebar_handle":
                stage = _handle_kind(arguments)
            elif name == "rebar_engine_call":
                stage = "engine_call:%s" % (arguments or {}).get("method")
            else:
                stage = "mcp:%s" % name
            _add(stage, time.perf_counter() - t0)

    M.Client.call = call
    orig_ctl_for = L._ctl_for

    def ctl_for(date, data_dir):
        t0 = time.perf_counter()
        ctl = orig_ctl_for(date, data_dir)
        _add("ctl_for", time.perf_counter() - t0)
        return ctl

    L._ctl_for = ctl_for


install()


def _job(job, work, timeout):
    global STAGES
    STAGES = []
    index, q = job
    t0 = time.perf_counter()
    row = L.run_case(index, q, work, timeout=timeout)
    wall = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    agg = collections.Counter()
    counts = collections.Counter()
    for stage, sec in STAGES:
        agg[stage] += sec
        counts[stage] += 1
    return {
        "index": index, "qid": q["question_id"], "type": q["question_type"],
        "latency_s": row["latency_s"], "wall_s": round(wall, 3),
        "em": row["em"], "error": row.get("error"),
        "self_cpu_s": round(time.process_time(), 3),
        "child_cpu_s": round(ru.ru_utime + ru.ru_stime, 3),
        "stages": {k: {"n": counts[k], "s": round(v, 3)}
                   for k, v in agg.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--reuse", action="store_true",
                    help="keep worker processes (maxtasksperchild=None)")
    args = ap.parse_args(argv)

    cases = L.load_cases()
    if args.sample:
        import qa_bench as Q
        cases = Q.stratified_sample(cases, args.sample)
    cases = cases[:args.limit] if args.limit and not args.sample else cases
    work = args.work or "/data/agent-work/tmp/mv-prof-pool"
    os.makedirs(work, exist_ok=True)
    jobs = list(enumerate(cases))
    t0 = time.time()
    ctx = multiprocessing.get_context("spawn")
    import functools
    fn = functools.partial(_job, work=work, timeout=args.timeout)
    with ctx.Pool(processes=args.workers,
                  maxtasksperchild=None if args.reuse else 1) as pool:
        results = list(pool.imap_unordered(fn, jobs, chunksize=1))
    wall = time.time() - t0
    results.sort(key=lambda r: r["index"])
    agg = collections.Counter()
    counts = collections.Counter()
    for r in results:
        for k, v in r["stages"].items():
            agg[k] += v["s"]
            counts[k] += v["n"]
    lat = sorted(r["latency_s"] for r in results)
    out = {
        "workers": args.workers, "n": len(results),
        "wall_s": round(wall, 2),
        "sum_latency_s": round(sum(lat), 1),
        "median_s": round(lat[len(lat) // 2], 2) if lat else 0,
        "p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else 0,
        "total_self_cpu_s": round(sum(r["self_cpu_s"] for r in results), 1),
        "total_child_cpu_s": round(sum(r["child_cpu_s"] for r in results), 1),
        "stages": {k: {"n": counts[k], "s": round(v, 2)}
                   for k, v in agg.most_common()},
        "rows": results,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
