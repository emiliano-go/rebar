#!/usr/bin/env python3
"""qa_bench gates: every case is isolated in its own process and archive.

The failure this pins is the one the old loop had: the organ archive and data
root are read by the MCP server when it starts, so setting them mid-run left
every case ingesting into (and reading back) the live workspace archive. The
run still printed a number, which is the worst way to fail.

Skips when the LongMemEval oracle slice or the organ binary is not present:
this is an integration gate, not a unit test.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import qa_bench  # noqa: E402
import longmemeval_run as L  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-58s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def organ_bin():
    got = os.environ.get("REBAR_ORGAN_RS_BIN")
    if got:
        return got
    guess = os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ")
    return guess if os.path.exists(guess) else None


def main():
    bin_path = organ_bin()
    if not os.path.exists(L.DATA) or not bin_path:
        print("QA-BENCH-SKIP %s%s" % (
            "no LongMemEval oracle slice "
            if not os.path.exists(L.DATA) else "",
            "no organ binary" if not bin_path else ""))
        return 0
    os.environ["REBAR_ORGAN_RS_BIN"] = bin_path

    summary, rows = qa_bench.run(limit=2, workers=2)

    gate("both cases ingested into their own archive",
         summary["ingest_ok"] == [2, 2], summary["ingest_ok"])
    gate("one row per case", len(rows) == 2, [r["qid"] for r in rows])
    gate("rows are distinct cases", len({r["qid"] for r in rows}) == 2, rows)
    archives = [os.path.join(L.WORK, "qa_%d" % i, "organ") for i in range(2)]
    gate("each case has its own archive directory",
         all(os.path.isdir(a) for a in archives), archives)
    gate("the two archives are not the same directory",
         len({os.path.realpath(a) for a in archives}) == 2, archives)
    gate("no case was answered from a failed ingest",
         all(r["ingest_ok"] for r in rows),
         [(r["qid"], r["ingest_status"]) for r in rows])
    gate("rows carry the diagnostics a miss is read from",
         all({"tool", "reason", "n_records"} <= set(r)
             and isinstance(r["n_records"], int) for r in rows),
         [{k: r.get(k) for k in ("tool", "reason", "n_records")}
          for r in rows])
    gate("the parent environment is left clean",
         "REBAR_ORGAN_RS_ARCHIVE" not in os.environ
         and "REBAR_DATA_ROOT" not in os.environ,
         {k: os.environ.get(k) for k in
          ("REBAR_ORGAN_RS_ARCHIVE", "REBAR_DATA_ROOT")})

    print("QA-BENCH-TEST-DONE %d pass, %d fail"
          % (8 - len(FAILS), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    # The guard matters: the pool's forkserver re-imports this file as
    # __mp_main__, and an unguarded body would start the benchmark inside
    # every worker.
    sys.exit(main())
