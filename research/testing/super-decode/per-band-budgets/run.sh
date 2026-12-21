#!/usr/bin/env bash
# Per-band budgets test matrix for finding 12. Run from this directory.
# CPU-only, no model servers, no GPU. Host is shared: load is recorded.
set -u
cd "$(dirname "$0")"
WT=/data/agent-work/wt-test-superdecode-bands
BIN=$WT/decoder-rs/target/release/bandprof
DUMP=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
TEXT=$WT/decoder-rs/src/model.rs
export TMPDIR=/data/agent-work/tmp
EVENTS=l2_cache_req_stat.ic_dc_miss_in_l2,l2_cache_req_stat.ic_dc_hit_in_l2,instructions,cycles
mkdir -p logs
: > logs/exits.txt

{
  echo "date $(date -Is)"
  echo "uptime $(uptime)"
  echo "git $(git -C $WT rev-parse --short HEAD)"
  uname -a
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|L1d|L2|L3'
  rustc --version
  echo "bin $BIN"
  echo "dump $DUMP"
} > logs/env.txt

# A. per-band time share at 1/2/4/8 threads, 512 and 2048, 16 decode bytes.
for T in 1 2 4 8; do
  for C in 512 2048; do
    for R in 1 2 3; do
      RB_BAND_PROFILE=1 RB_THREADS=$T "$BIN" "$DUMP" $C 16 profile "$TEXT" \
        > logs/time-c${C}-t${T}-r${R}.out 2> logs/time-c${C}-t${T}-r${R}.err
      echo "time-c${C}-t${T}-r${R} exit=$?" >> logs/exits.txt
    done
  done
done

# B. L2 attribution: full run, then one layer at a time plus an empty stack
# (RB_BAND_ONLY=99 runs no layer), all at one thread.
for C in 512 2048; do
  for R in 1 2 3; do
    perf stat -e "$EVENTS" "$BIN" "$DUMP" $C 8 l2 "$TEXT" \
      > logs/l2full-c${C}-r${R}.out 2> logs/l2full-c${C}-r${R}.err
    echo "l2full-c${C}-r${R} exit=$?" >> logs/exits.txt
  done
  for L in 0 1 2 3 4 5 6 7 99; do
    for R in 1 2 3; do
      RB_BAND_ONLY=$L perf stat -e "$EVENTS" "$BIN" "$DUMP" $C 8 l2 "$TEXT" \
        > logs/l2band${L}-c${C}-r${R}.out 2> logs/l2band${L}-c${C}-r${R}.err
      echo "l2band${L}-c${C}-r${R} exit=$?" >> logs/exits.txt
    done
  done
done

# C. margin sensitivity: f16-mantissa cut and residual skip, one band at a time.
for C in 512 2048; do
  for M in probe probe-skip; do
    for R in 1 2; do
      RB_THREADS=1 "$BIN" "$DUMP" $C 8 $M "$TEXT" \
        > logs/${M}-c${C}-r${R}.out 2> logs/${M}-c${C}-r${R}.err
      echo "${M}-c${C}-r${R} exit=$?" >> logs/exits.txt
    done
  done
done

# D. global f16 weights: what precision buys today (one switch for all bands).
for C in 512 2048; do
  for R in 1 2 3; do
    REBAR_RS_F16=1 RB_THREADS=1 "$BIN" "$DUMP" $C 16 profile "$TEXT" \
      > logs/f16-c${C}-r${R}.out 2> logs/f16-c${C}-r${R}.err
    echo "f16-c${C}-r${R} exit=$?" >> logs/exits.txt
  done
done

{
  echo "date $(date -Is)"
  echo "uptime $(uptime)"
} >> logs/env.txt
echo "done"
