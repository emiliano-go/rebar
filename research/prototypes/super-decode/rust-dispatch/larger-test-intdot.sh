#!/usr/bin/env bash
# Larger test for findings 31/32: 8-row blocked integer-dot in the real decoder.
# Needs artifacts this research worktree cannot build (product code is out of scope):
#   BIN     - servegate-like binary able to load a mixed-int8 dump
#   DUMP    - mixed-int8 dump (blocks int8, emb/head f16), made by the test agent
#   BATTERY - the repo's own quality gate command (taken from its docs, not invented here)
set -u
: "${BIN:?set BIN}" "${DUMP:?set DUMP}" "${BATTERY:?set BATTERY}"
OUT=${OUT:-$(dirname "$0")/larger-test}
mkdir -p "$OUT"
ROWS=${ROWS:-128}
for spec in "f32:" "f16:REBAR_RS_F16=1" "int8:RB_RS_INT8=1"; do
  name=${spec%%:*}; envs=${spec#*:}
  env $envs RB_THREADS=1 perf stat -e L2-dcache-load-misses,L2-dcache-loads,LLC-load-misses \
    "$BIN" "$DUMP" 3 > "$OUT/$name.txt" 2> "$OUT/$name.perf"
  echo "== $name"
  awk -v r="$ROWS" '$1 == r {print "rows", $1, "rows/s", $9}' "$OUT/$name.txt"
  grep -E 'L2-dcache|LLC' "$OUT/$name.perf" || true
done
echo "== bars: int8/f32 >= 1.8x at 128 rows, L2 demand-miss <= 10%, e2e >= 1.3x, battery no regression"
echo "battery: $BATTERY"
