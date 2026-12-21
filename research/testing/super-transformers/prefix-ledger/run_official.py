#!/usr/bin/env python3
"""Run the official BFCL v3 multi-turn suite with the PrefixLedger agent.

Same data, checkers and aggregation as ``tool_system/bfcl_official.py``; only
the multi-turn driver class is replaced (subclass, no product edit).

    TMPDIR=/data/agent-work/tmp/pl-full \\
    PYTHONPATH=$PWD:$PWD/tool_system \\
    REBAR_FASTPATH_LIB=<checkout>/core-rs/target/release/librebar_core.so \\
    PL_MODE=full /data/agent-work/bfcl-venv/bin/python run_official.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    parent = os.path.dirname(ROOT)
    if parent == ROOT:
        raise SystemExit("worktree root not found from %s" % HERE)
    ROOT = parent
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)

import bfcl_official as BO                    # noqa: E402
import bfcl_mt_agent as MT                   # noqa: E402
from ledger_agent import LedgerAgent, STATS, reset_stats   # noqa: E402


def main():
    MT.MultiTurnAgent = LedgerAgent
    BO._prepare_bfcl()
    BO._setup_work()
    data_dir = BO._data_dir()
    raw = os.environ.get("PL_CATEGORIES") or " ".join(BO.MULTI_TURN)
    categories = raw.replace(",", " ").split()
    limit = int(os.environ.get("PL_LIMIT") or 0)
    mode = os.environ.get("PL_MODE") or "full"
    out_path = os.environ.get("PL_JSON") or os.path.join(
        os.environ.get("TMPDIR") or "/tmp", "pl-summary.json")

    scores, details, stats = {}, {}, {}
    for category in categories:
        reset_stats()
        path = os.path.join(data_dir, "BFCL_v3_%s.json" % category)
        instances = BO.load_instances(path)
        possible = BO.load_possible_answers(data_dir, category)
        got = BO.run_multi_turn(category, instances, possible, data_dir, limit)
        scores[category] = got
        details[category] = got
        stats[category] = dict(STATS)
        print("CATEGORY %-22s %5d/%5d = %6.2f%%  turn_exact %d/%d  "
              "errors %s"
              % (category, got["correct_count"], got["total_count"],
                 100.0 * got["accuracy"], got["turn_exact"],
                 got["turn_total"],
                 dict(list(got["error_types"].items())[:5])))
        print("  LEDGER %s" % json.dumps(stats[category], sort_keys=True))

    sections = BO.aggregate(scores)
    print()
    print("OFFICIAL BFCL v3 (bfcl-eval 2025.6.11 metric)  PL_MODE=%s" % mode)
    for name in ("non_live", "live", "multi_turn"):
        print("  %-10s %6.2f%%" % (name.upper(), 100.0 * sections[name]))
    print("  %-10s %6.2f%%" % ("OVERALL", 100.0 * sections["overall"]))
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"model": BO.MODEL_NAME, "mode": mode,
                   "sections": sections,
                   "categories": {k: {kk: vv for kk, vv in v.items()
                                      if kk != "rows"}
                                  for k, v in details.items()},
                   "stats": stats,
                   "rows": {k: v["rows"] for k, v in details.items()}}, fh)
    print("SUMMARY_JSON", out_path)
    print("PL-DONE")


if __name__ == "__main__":
    main()
