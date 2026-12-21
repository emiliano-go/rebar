#!/usr/bin/env bash
# Larger test for super-decode findings 31/32: integer-dot int8 decode in the real decoder.
#
#   BIN     servegate with the int8 shadow (decoder-rs/target/release/servegate)
#   DUMP    the RBW1 checkpoint dump (models/rebar-intent-v3d.pt.rs.bin)
#   BATTERY the repo quality gate (python3 run_suites.py)
#
# The mixed-int8 weights are materialized at load (RB_RS_INT8), because RBW1
# carries f32 payloads only; emb/head stay f16. See RESULTS.md.
#
# Usage: BIN=... DUMP=... BATTERY=... ./run_intdot_l2.sh
set -u
: "${BIN:?set BIN}" "${DUMP:?set DUMP}" "${BATTERY:?set BATTERY}"
OUT=${OUT:-$(dirname "$0")/raw-run}
ROWS=${ROWS:-128}
mkdir -p "$OUT"

# 1. interleaved end-to-end (one process; ratios cancel host load)
RB_THREADS=1 "$BIN" "$DUMP" hot2 "$ROWS" "${REPS:-20}" > "$OUT/hot2-1t.txt" 2>&1
echo "hot2 1t exit=$?"

# 2. perf counters, one thread, per variant
EV=cycles,instructions,l2_cache_accesses_from_dc_misses,l2_cache_misses_from_dc_misses
EV=$EV,ls_dmnd_fills_from_sys.int_cache,ls_dmnd_fills_from_sys.mem_io_local
for spec in "f32::100" "f16:REBAR_RS_F16=1:100" "int8:RB_RS_INT8=1 RB_RS_INT8_ACTBITS=7:40"; do
  name=${spec%%:*}; rest=${spec#*:}; envs=${rest%%:*}; reps=${rest##*:}
  env $envs RB_THREADS=1 perf stat -e "$EV" -- taskset -c 2 \
    "$BIN" "$DUMP" hot "$ROWS" "$reps" > "$OUT/perf-$name.txt" 2>&1
  echo "perf $name exit=$?"
done

# 3. quality: weight-only, exact 8-bit scalar, fast 7-bit weight, fast 7-bit act
RB_THREADS=1 "$BIN" "$DUMP" parity-int8w "$ROWS" > "$OUT/q-weight-only.txt" 2>&1
RB_THREADS=1 RB_RS_INT8_SCALAR=1 "$BIN" "$DUMP" parity-int8 "$ROWS" > "$OUT/q-8bit-exact.txt" 2>&1
RB_THREADS=1 RB_RS_INT8_WBITS=7 "$BIN" "$DUMP" parity-int8 "$ROWS" > "$OUT/q-7bit-weight.txt" 2>&1
RB_THREADS=1 RB_RS_INT8_ACTBITS=7 "$BIN" "$DUMP" parity-int8 "$ROWS" > "$OUT/q-7bit-act.txt" 2>&1
echo "quality exit=$?"

# 4. repo battery
$BATTERY > "$OUT/battery.txt" 2>&1
echo "battery exit=$?"
