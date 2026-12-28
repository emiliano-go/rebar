"""SVAMP (held out of training) through organ.internal.word_problem: right, wrong, time each."""
import json
import os
import sys
import time

from organ.internal import word_problem

os.environ["REBAR_WORD_MODEL"] = sys.argv[1]
rows = json.load(open(sys.argv[2]))[:int(sys.argv[3])]
right = none = 0
started = time.time()
for r in rows:
    question = f"{r['Body'].rstrip('. ')}. {r['Question']}"
    got = word_problem.solve(question)
    if got is None:
        none += 1
    else:
        right += abs(got[1] - float(r["Answer"])) < 1e-6
print(f"{sys.argv[1].rsplit('/', 1)[-1]}: right {right}, wrong {len(rows) - right - none}, "
      f"not tried {none}, of {len(rows)}, {(time.time() - started) / len(rows):.2f} s each")
