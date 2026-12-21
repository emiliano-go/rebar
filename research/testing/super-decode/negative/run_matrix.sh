#!/usr/bin/env bash
# Price each decode lever against the real checkpoint, one process per run.
#
# Every run is the same workload (a fixed byte stream, fixed lengths) with one
# environment switch changed. Two kinds of run are made per variant:
#   record - one pass over 512 positions, writing/reading logits for parity
#   timing - a short prefill+decode, repeated REPS times, interleaved
#            round-robin so a load spike hits every variant, not just one
#
# The host is shared and often heavily loaded, so wall-clock is the noisy
# part: the report uses the minimum over repetitions as the estimate of the
# uncontended cost and the median to show the spread. The worker pool is
# switched off for every run: under contention its spinning lanes cost more
# than they save (measured 20x on decode), and decode is one row anyway.
#
# Usage: run_matrix.sh [levers-binary] [weights] [reps]
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(git -C "$HERE" rev-parse --show-toplevel)
BIN=${1:-${LEVERS_BIN:-/data/agent-work/tmp/target-superdecode-neg/release/levers}}
W=${2:-${WEIGHTS:-/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin}}
REPS=${3:-12}
TOK=${TOK:-$ROOT/decoder-rs/src/model/block.rs}
OUT=${OUT:-$HERE/results.jsonl}
LOG=${LOG:-$HERE/commands.log}
REF=${REF:-/data/agent-work/tmp/superdecode-neg-ref.f32}

# label|environment. Keep the baseline first.
VARIANTS=(
  "base|"
  "kv_f16|RB_KV=f16"
  "kv_int8|RB_KV=int8"
  "weights_f16|REBAR_RS_F16=1"
  "skip25|RB_LAYER_SKIP=1,5"
  "skip50|RB_LAYER_SKIP=1,3,5,7"
  "route_0.9|RB_LAYER_ROUTE=0.9"
  "route_1.0|RB_LAYER_ROUTE=1.0"
  "prefetch_8|RB_PREFETCH=8"
  "prefetch_16|RB_PREFETCH=16"
  "prefetch_32|RB_PREFETCH=32"
  "window_64|RB_WINDOW=64"
  "window_256|RB_WINDOW=256"
  "window_512|RB_WINDOW=512"
  "window_1|RB_WINDOW=1"
  "kv_f16_window512|RB_KV=f16 RB_WINDOW=512"
  "kv_int8_window512|RB_KV=int8 RB_WINDOW=512"
  "weights_f16_prefetch16|REBAR_RS_F16=1 RB_PREFETCH=16"
)

PARITY=(--record 512 --warmup 128 --record-only)
TIMING=(--prefill 256 --decode 64 --rounds 2 --timing-only)

mkdir -p "$(dirname "$OUT")" "$(dirname "$REF")"
if [ "${APPEND:-0}" != "1" ]; then
  : > "$OUT"
  : > "$LOG"
fi

run() { # label env-string extra...
  local label=$1 envs=$2
  shift 2
  local -a cmd=(env RB_POOL=0 $envs "$BIN" "$W" --tokens "$TOK" "$@" --label "$label")
  local start end rc
  start=$(date +%s.%N)
  "${cmd[@]}" >> "$OUT"
  rc=$?
  end=$(date +%s.%N)
  printf '%s rc=%d wall=%.3fs :: %s\n' \
    "$(date -Is)" "$rc" "$(awk "BEGIN{printf \"%.3f\", $end - $start}")" "${cmd[*]}" >> "$LOG"
  return 0
}

# The reference logits come from the baseline once; every variant is scored
# against them. A baseline run in the loop re-scores itself, which is the
# sanity check that parity is exactly zero when nothing changed.
run base "" "${PARITY[@]}" --logits-out "$REF"
for entry in "${VARIANTS[@]}"; do
  label=${entry%%|*}
  envs=${entry#*|}
  run "$label" "$envs" "${PARITY[@]}" --ref "$REF"
done
for _ in $(seq 1 "$REPS"); do
  for entry in "${VARIANTS[@]}"; do
    label=${entry%%|*}
    envs=${entry#*|}
    run "$label" "$envs" "${TIMING[@]}"
  done
done

echo "wrote $OUT and $LOG"
