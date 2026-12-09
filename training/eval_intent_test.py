"""Where a scored run leaves its per-row detail.

The runlog keeps rows small by dropping `detail`, and a paired comparison needs
exactly that, so a run that keeps no report is a measurement that can never be
compared against another one. The first two audits of the 8,192-byte run were
measured that way - tagged, recorded, and unpairable - and the cost was a bound
that could only be tightened by scoring ten times as many rows.

The rule is written down as cases because it is a convention rather than a
computation, and a convention that lives only in an incantation is forgotten the
next time somebody launches an audit from memory: an explicit path wins, a tagged
run files its report beside the runlog, and a run with no name writes nothing at
all rather than scattering files into the caller's directory.

It needs no model and no device, so it runs in a second.
"""
import os

import eval_intent as E

FAILS = []


def gate(name, ok, detail=None):
    if ok:
        print("  -OK %s" % name)
    else:
        print("  -FAILED %s%s"
              % (name, "" if detail is None else " %r" % (detail,)))
        FAILS.append(name)


def main():
    runlog = "/data/ornith-byte/xctx/runs.jsonl"

    gate("an explicit path is used as given",
         E.report_path("aud300-s600", "/tmp/x.json", runlog) == "/tmp/x.json")

    gate("a tagged run files its report beside the runlog",
         E.report_path("aud300-s600", "", runlog)
         == "/data/ornith-byte/xctx/eval/aud300-s600.json",
         E.report_path("aud300-s600", "", runlog))

    gate("one tag maps to one report, so a re-run replaces it",
         E.report_path("t", "", runlog) == E.report_path("t", "", runlog)
         and E.report_path("t", "", runlog).endswith("/eval/t.json"))

    gate("an absolute runlog cannot be moved by the working directory",
         os.path.isabs(E.report_path("t", "", runlog)))

    gate("a run with no tag and no path writes nothing",
         E.report_path("", "", runlog) == "")

    gate("a run with logging off writes nothing to the working directory",
         E.report_path("aud300-s600", "", "") == "")

    print("EVAL-INTENT-OK" if not FAILS else "EVAL-INTENT-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
