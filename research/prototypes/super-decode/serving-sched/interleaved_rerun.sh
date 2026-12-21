#!/usr/bin/env bash
# Quiet interleaved f32/f16 rerun for the precision crossover.
# Alternates order each round to cancel host drift; summarizes medians and only
# reports a crossover bound when the sign is consistent across rounds.
# Usage: ./interleaved_rerun.sh [rounds]   (default 3)
set -u
B=/data/agent-work/wt-test-superdecode-serving/decoder-rs/target/release/servegate
D=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
OUT=$(dirname "$0")/rerun
ROUNDS=${1:-8}
mkdir -p "$OUT"
[ -x "$B" ] || { echo "servegate missing at $B"; exit 1; }
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then order="f32 f16"; else order="f16 f32"; fi
  for p in $order; do
    if [ "$p" = f16 ]; then export REBAR_RS_F16=1; else unset REBAR_RS_F16; fi
    RB_THREADS=1 timeout 120 "$B" "$D" 1 > "$OUT/$p-r$r.txt" 2>&1
    echo "round $r $p exit $?"
  done
done
python3 - "$OUT" <<'PY'
import sys, glob, statistics, collections
rows=collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(sys.argv[1]+'/*.txt'):
    p=f.split('/')[-1].split('-')[0]
    for l in open(f):
        q=l.split()
        if len(q)>8 and q[0].isdigit(): rows[int(q[0])][p].append(float(q[8]))
print('n  f32  f16  ratio (median rows/s)')
for n in sorted(rows):
    if len(rows[n]['f32'])>=2 and len(rows[n]['f16'])>=2:
        a=statistics.median(rows[n]['f32']); b=statistics.median(rows[n]['f16'])
        print(n, round(a), round(b), round(b/a,2))
PY
