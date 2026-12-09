#!/usr/bin/env python3
"""One place that writes a line to the run ledger, and the two fields that make it read.

Everything in this program inspects the ledger: `skill_curve` finds a run's checkpoints
through it, `stage_verdict` reads a gate's ruling out of it, and the turn protocol this
plan runs under begins by reading its tail. Six writers appended with their own three
lines of open, encode and close, which is how one contract asserted in six places becomes
six contracts - and this one already had. An eval row says `kind: eval`, a gate row
`kind: gate`, a copy-ceiling row `kind: copy-ceiling`, and the training record added
yesterday said `event: start`, a second name for the same idea that no row in the ledger
carried: a reader asking `kind` saw every eval and no training run, and a reader asking
`event` saw nothing at all, across 155 rows.

So the append lives here and two fields are required rather than hoped for. `kind` says
what the row is, because a row that does not say cannot be found by anything except a
reader who already knows what to look for - and the whole point of a log is to be read by
something that does not. `at` says when, because a row without a time cannot be ordered
against the run it describes, and putting a verdict, an eval and a training step on one
line of time is what the log is for.

The set of kinds is closed. A new kind of record changes what the log can answer, so it is
a decision here rather than a string at a call site.
"""

import json

# A training run writes start and end. Everything else writes one row.
KINDS = ("start", "end", "eval", "gate", "copy-ceiling")


def append(record, path, kinds=KINDS):
    """Append one record as one line. Returns it, or None when the log is switched off.

    Returned rather than discarded so a caller can print what it wrote: a writer that
    cannot say what it recorded usually turns out to have recorded the wrong thing.
    """
    if not path:
        return None
    missing = [key for key in ("kind", "at") if not record.get(key)]
    if missing:
        raise ValueError(("a ledger record has to carry %s, and this one carries %s"
                          % (" and ".join(missing), sorted(record)))[:400])
    if record["kind"] not in kinds:
        raise ValueError("unknown ledger kind %r: the log answers for %s"
                         % (record["kind"], ", ".join(kinds)))
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record
