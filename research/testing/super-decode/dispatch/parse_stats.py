"""Parse `RB_STATS=1` pool lines into one JSON row per run.

Each line looks like
  pool-stats workers=8 dispatches=2301 join_ms=3982.838 parks=14852 \
    busy_ms=[47.7, ...] claims=[1817, ...] busy_mean_ms=53.4 ...
so lists are parsed before the flat key=value pairs.
"""
import json
import re
import sys

rows = []
for line in open(sys.argv[1]):
    name, env, rest = line.rstrip("\n").split("\t", 2)
    rest = rest.removeprefix("pool-stats ")
    row = {"config": name, "env": env}
    for key in ("busy_ms", "claims"):
        m = re.search(rf"\b{key}=\[([^\]]*)\]", rest)
        if m:
            row[key] = [float(v) for v in m.group(1).split(",") if v.strip()]
            rest = rest[: m.start()] + rest[m.end():]
    for k, v in re.findall(r"(\w+)=([^\s]+)", rest):
        try:
            row[k] = float(v) if "." in v else int(v)
        except ValueError:
            row[k] = v
    rows.append(row)
json.dump(rows, sys.stdout)
print()
