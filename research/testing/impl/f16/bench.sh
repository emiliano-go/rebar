#!/usr/bin/env bash
# Weight-precision sweep on the real decoder: prefill (multi-row batched call)
# and decode (one row per step) at T threads, plus the load-time memory census.
#
# usage: bench.sh <release-dir> <weights> <out-dir> [reps]
set -u
BIN_DIR=${1:?release dir}
W=${2:?weights}
OUT=${3:?out dir}
REPS=${4:-3}
mkdir -p "$OUT"
export TMPDIR=${TMPDIR:-/data/agent-work/tmp}

declare -A MODE_ENV=(
  [f32]=""
  [f16-all]="REBAR_RS_F16=1"
  [f16-emb]="REBAR_RS_F16=mixed"
  [f16-blocks]="REBAR_RS_F16=blocks"
  [f16-all-matvec]="REBAR_RS_F16=1 RB_F16_MATMAT=0"
)

for mode in f32 f16-all f16-emb f16-blocks f16-all-matvec; do
  for T in 1 4 8 16; do
    for rep in $(seq 1 "$REPS"); do
      f="$OUT/bench-$mode-T$T-r$rep.txt"
      env ${MODE_ENV[$mode]} RB_THREADS=$T "$BIN_DIR/bench" "$W" 2048 128 >"$f" 2>"$OUT/bench-$mode-T$T-r$rep.err"
      echo "$mode T=$T rep=$rep exit=$?"
    done
  done
  env ${MODE_ENV[$mode]} RB_THREADS=8 "$BIN_DIR/mem_census" "$W" 2048 128 >"$OUT/census-$mode.txt" 2>&1
  echo "census $mode exit=$?"
done
