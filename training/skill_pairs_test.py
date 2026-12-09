#!/usr/bin/env python3
"""The sweep's door to the paired comparison's gates.

`skill_pairs` keeps its gates beside the arithmetic they guard, behind `--self-test`.
This is the other half: the same gates run with everything else, so a refusal that
regresses is caught by the standing sweep instead of by whoever remembers the flag - and
the flag itself had to be fixed for this file to be possible, because it used to demand
two reports and therefore could not be run on its own.

What these gates protect is the claim every skill number in the plan rests on: that four
cells account for every row, and that the two ways a pairing can be wrong are refused
rather than absorbed. A shorter run refused rather than truncated, because pairing a
prefix against a prefix reports a difference that is really a shorter corpus. And a
same-length run on different rows refused too, because `rows_sha` exists to tell the same
number of rows from the same rows, and two 300-row corpora would otherwise pair silently
and let the chi-square describe the distance between the corpora.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import skill_pairs


def main():
    return skill_pairs.self_test()


if __name__ == "__main__":
    sys.exit(main())
