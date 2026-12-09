#!/usr/bin/env python3
"""The sweep's door to the reach curve's gates.

reach_curve keeps its gates beside the code they guard, behind --self-test. This is the
other half of the arrangement, for the same reason it exists for the skill curve: the
standing sweep runs them, so a refusal that regresses is caught by the suite rather than
by whoever remembers to type a flag.

What they protect is narrow and load-bearing, and every one of them is a way to score a
model that is not the one that ran. A checkpoint carrying a summarised carry, scored by
the ring decoder, answers from a different past. The same checkpoint scored without
--summary-tiles drops its compressor, because load_model is strict=False and a dropped
weight is a log line rather than an error. And a report drawn beside the others at another
window or bank describes a different claim entirely. None of those throws; all three print
a number.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import reach_curve


def main():
    return reach_curve.self_test()


if __name__ == "__main__":
    sys.exit(main())

