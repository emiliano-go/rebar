#!/usr/bin/env python3
"""The sweep's door to the window-placement gates.

`eval_window.py` keeps its gates beside the placement arithmetic they guard, behind
`--self-test`. This is the other half: the same gates run with everything else, so a
regression in the reach instrument is caught by the standing sweep rather than by
whoever remembers the flag.

What they protect is the difference between measuring reach and looking as though you
did. The instrument could not previously say four things: whether a window was shorter
than its document at all (so three "depths" often showed one whole document and a table
of results was a single stimulus decoded three times), which way round `depth` runs (it
counts the reach placed *before* the answer, so depth 1/6 is the hard end and every
bucket label said the opposite), whether the answer had really landed inside the bytes
shown (it was asserted with `shown = True`), and how many rows were sliced at all - which
is why a run could report a depth profile over zero sliced rows.

A gate that cannot run is not a gate, so the suite's `--self-test` also stopped demanding
a checkpoint and a val file it never reads.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_window


def main():
    return eval_window.self_test()


if __name__ == "__main__":
    sys.exit(main())
