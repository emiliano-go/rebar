"""Where a scored run leaves its detail, and which task each row is.

The runlog keeps rows small by dropping `detail`, and a paired comparison needs
exactly that, so a run that keeps no report is a measurement that can never be
compared against another one. The first two audits of the 8,192-byte run were
measured that way - tagged, recorded, and unpairable - and the cost was a bound
that could only be tightened by scoring ten times as many rows.

The second convention is that a row belongs to one of two tasks. Twice now the
headline has been read as if it named one: `exact` counts a correct `none` the same
as a correct command, and `exact / answered` divides by a set that excludes a third
of its own numerator. Both rules are written down as cases because they are
conventions rather than computations, and a convention that lives only in an
incantation is forgotten the next time somebody launches an audit from memory: an
explicit path wins, a tagged run files its report beside the runlog, a run with no
name writes nothing at all, and a row whose answer is `none` is an abstention
rather than a command.

It needs no model and no device, so it runs in a second.
"""
import os

import eval_intent as E
import holdout_audit as HA

FAILS = []


def gate(name, ok, detail=None):
    if ok:
        print("  -OK %s" % name)
    else:
        print("  -FAILED %s%s"
              % (name, "" if detail is None else " %r" % (detail,)))
        FAILS.append(name)


def _normalised_only_differs(raw, want):
    """Whether a decode scores a hit only because normalise rewrote it.

    The pair the summary now reports, written as the rule rather than as the
    two booleans: a hit whose raw bytes already matched, and a hit that did not.
    """
    got = E.normalise(raw)
    return bool(got) and got == E.normalise(want) and raw != want


def main():
    runlog = "/data/ornith-byte/xctx/runs.jsonl"

    gate("a normalisation-only difference is a rescue, not a raw hit",
         _normalised_only_differs("Call  add_note  ", "call add_note"))
    gate("bytes that already match are a raw hit",
         not _normalised_only_differs("call add_note", "call add_note"))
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

    # The audit set is two tasks, and `exact` blends them. A rate that cannot say
    # which task it is over is the sort of figure that reads as 22.5% when it is
    # really 10.2% (§2.37), so the split is a property of the row rather than a
    # judgement made while reading a table.
    gate("a row whose answer is no tool is an abstention",
         E.is_abstention({"want": "none"}))
    gate("a row whose answer is a command is not an abstention",
         not E.is_abstention({"want": "add milk to my shopping list"}))
    gate("case and padding do not decide which task a row is",
         E.is_abstention({"want": "  None "})
         and not E.is_abstention({"want": "none of these"}))
    gate("an empty target counts with the abstentions, not the commands",
         E.is_abstention({"want": ""}) and not E.is_abstention({"want": "60 days"}))

    # A headline scored on rows that also sit in train is a recall measure, not
    # a generalization measure. The audit reports the overlap and clean_rows
    # keeps only rows whose normalized source text is absent from train.
    val = [
        {"text": "Add milk", "target": "add milk to my shopping list"},
        {"text": "fresh phrasing for eggs", "target": "add eggs to my shopping list"},
    ]
    train = [{"text": "add milk", "target": "add milk to my shopping list"}]
    stats = HA.audit(val, train)
    gate("text overlap is counted after normalization",
         stats["text_overlap"] == 1 and stats["total"] == 2, stats)
    gate("clean_rows drops the overlapping text",
         HA.clean_rows(val, train) == [val[1]])
    gate("a value present in the target is recorded for span copy",
         E.gold_values({"target": "mark membrillo as bought",
                        "value": "membrillo"}) == ["membrillo"])
    gate("a value absent from the target is not scored as copied",
         E.gold_values({"target": "add milk to my shopping list",
                        "value": "membrillo"}) == [])

    print("EVAL-INTENT-OK" if not FAILS else "EVAL-INTENT-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
