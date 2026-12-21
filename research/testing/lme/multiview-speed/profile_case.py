#!/usr/bin/env python3
"""Per-stage wall profile of one LME case through the real answer path.

Instruments the harness and the MCP client (never the product): server start,
docs ingest, each teach/confirm/question handle, and every other engine call.
Also reports CPU time, because the parent's wall clock hides the child server.
"""
import json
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


def main(argv):
    index = int(argv[0]) if argv else 0
    cases = L.load_cases()
    q = cases[index]
    work = os.environ.get("PROF_WORK") or "/data/agent-work/tmp/mv-prof"
    os.makedirs(work, exist_ok=True)

    orig_ctl_for = L._ctl_for

    def ctl_for(date, data_dir):
        t0 = time.perf_counter()
        ctl = orig_ctl_for(date, data_dir)
        _add("ctl_for", time.perf_counter() - t0)
        return ctl

    L._ctl_for = ctl_for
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

    t0 = time.perf_counter()
    row = L.run_case(index, q, work, timeout=600)
    total = time.perf_counter() - t0

    agg = {}
    for stage, sec in STAGES:
        agg.setdefault(stage, [0, 0.0])
        agg[stage][0] += 1
        agg[stage][1] += sec
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({
        "index": index, "qid": q["question_id"], "type": q["question_type"],
        "total_s": round(total, 3), "latency_s": row["latency_s"],
        "em": row["em"], "pred": row["pred"][:120],
        "rss_mb": round(row["rss_kb"] / 1024.0, 1),
        "child_maxrss_mb": round(row["child_rss_kb"] / 1024.0, 1),
        "self_cpu_s": round(time.process_time(), 3),
        "child_cpu_s": round(ru.ru_utime + ru.ru_stime, 3),
        "stages": {k: {"n": v[0], "s": round(v[1], 3)}
                   for k, v in sorted(agg.items(), key=lambda kv: -kv[1][1])},
    }, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
