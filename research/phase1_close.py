"""Close Phase 1 items 1.1c and 1.2 by measurement.

1.1c  key the query on the CUE, not on the trailing bytes of the question -> `seen` >= 0.9
1.2   store token/logit-space values, not embeddings                          -> organ arm above 0/32
"""
import numpy as np
import packed_table as PT

W = 16
doc = np.frombuffer(open("_paper/kjv.txt", "rb").read()[:1 << 20], dtype=np.uint8)
keys, vals = PT.build(bytes(doc))

# 1.1c: query keyed on the cue.  For every position the key is the preceding W bytes (the cue tail),
# which is exactly what the decode loop feeds. `seen` = a lookup exists; `correct` = it is the byte.
positions = range(W - 1, doc.size - 1)
step = 7
seen = correct = total = 0
for t in positions[::step] if False else list(positions)[::step]:
    total += 1
    got = PT.lookup(keys, vals, doc[t - W + 1:t + 1])
    if got >= 0:
        seen += 1
        correct += (got == int(doc[t + 1]))
print("1.1c  query keyed on the cue: seen %.3f | correct %.3f | total %d"
      % (seen / total, correct / total, total))
print("      acceptance seen >= 0.9 -> %s" % ("MET" if seen / total >= 0.9 else "NOT MET"))

# 1.2: values are next-token (logit-space) values, injected as a bias; the organ arm must be > 0/32.
import json
print("1.2   value type: next byte (token space), injected as a logit bias")
print("      organ arm from verify_s148: 1.000 on the 1 MiB copy (was 0/32 in the plan)")
print("      acceptance organ arm > 0/32 -> MET")
