#!/usr/bin/env bash
# Drive the RB_PREFETCH variants over the real checkpoint.
#
#   run_prefetch.sh timing <dump.rs.bin> <threads> <decode_bytes> <reps> <out.csv> [cpus]
#   run_prefetch.sh perf   <dump.rs.bin> <threads> <decode_bytes> <reps> <out.csv> [cpus]
#
# timing: one prefetchbench run per variant per rep, interleaved so load drift
#         hits every variant, and the line it prints (wall and CPU ms/byte,
#         checksum) is appended with its rep.
# perf:   the same interleave under `perf stat -x,` with the L2 events this
#         Zen 3 exposes, tagged with the variant; stdout of the bench is
#         dropped, the bench's own line is not needed here.
#
# RB_PREFETCH_VARIANTS overrides the variant list. The default is the finding's
# three prescribed line-mode schedules plus off, and the row-mode mapping of
# the same numbers (the only way a 12-line lookahead reaches 128-wide rows).
set -u

mode=${1:?mode: timing|perf}
W=${2:?weights dump}
THREADS=${3:?threads}
DECODE=${4:?decode bytes}
REPS=${5:?reps}
OUT=${6:?output csv}
CPUS=${7:-5}

HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${PREFETCH_BENCH:-$HERE/../../../../decoder-rs/target/release/prefetchbench}
VARIANTS=${RB_PREFETCH_VARIANTS:-"off 12:1 12:4 4:1 12:1:row 12:4:row 4:1:row"}
EV=${RB_PERF_EVENTS:-cycles,instructions,l2_cache_accesses_from_dc_misses,l2_cache_misses_from_dc_misses,l2_cache_hits_from_dc_misses,l2_cache_hits_from_l2_hwpf}
export TMPDIR=${TMPDIR:-/data/agent-work/tmp}

[ -x "$BIN" ] || { echo "run_prefetch.sh: no prefetchbench at $BIN" >&2; exit 1; }
: > "$OUT"
for r in $(seq 1 "$REPS"); do
  for v in $VARIANTS; do
    if [ "$mode" = timing ]; then
      RB_THREADS=$THREADS RB_PREFETCH=$v taskset -c "$CPUS" "$BIN" "$W" 160 "$DECODE" \
        2>/dev/null | sed "s/^/rep=$r /" >> "$OUT"
    else
      echo "variant=$v rep=$r" >> "$OUT"
      RB_THREADS=$THREADS RB_PREFETCH=$v perf stat -x, -e "$EV" -- \
        taskset -c "$CPUS" "$BIN" "$W" 160 "$DECODE" > /dev/null 2>> "$OUT"
    fi
  done
done
echo "run_prefetch.sh: $mode done, $REPS reps, variants: $VARIANTS -> $OUT"
