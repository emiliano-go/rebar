#!/usr/bin/env python3
"""The sweep's door to the skill curve's gates.

`skill_curve` keeps its gates beside the code they guard, behind `--self-test`, which is
where they are read while the arithmetic is being changed. This is the other half of the
arrangement: the same gates run with everything else, so an ordering or refusal that
regresses is caught by the standing sweep rather than by whoever remembers to type a flag.

What those gates protect is narrow and load-bearing. A curve that sorts its checkpoints as
text draws itself backwards - step4800 before step600 - and a curve that compares a
checkpoint scored on fewer rows than its baseline reports a difference that is really a
shorter corpus. Both would read as findings about a model instead of bugs in an auditor.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import skill_curve


def main():
    return skill_curve.self_test()


if __name__ == "__main__":
    sys.exit(main())
