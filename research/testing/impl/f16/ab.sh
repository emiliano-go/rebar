#!/usr/bin/env bash
# Paired precision A/B: alternate f32 and f16 in the same time window so a
# changing background load hits both, keep every raw run, report minima.
#
# usage: ab.sh <release-dir> <weights> <out-dir> [reps]
set -u
BIN=$1/bench
W=${2:?weights}
OUT=${3:?out dir}
REPS=${4:-5}
mkdir -p "$OUT"
export TMPDIR=${TMPDIR:-/data/agent-work/tmp}

run() { # mode T rep env...
  local mode=$1 T=$2 rep=$3; shift 3
  taskset -c "0-$((T - 1))" env "$@" RB_THREADS=$T "$BIN" "$W" 2048 128 \
    >"$OUT/ab-$mode-T$T-r$rep.txt" 2>"$OUT/ab-$mode-T$T-r$rep.err"
  echo "$mode T=$T r=$rep exit=$?"
}

for T in 1 4 8 16; do
  for rep in $(seq 1 "$REPS"); do
    run f32 "$T" "$rep"
    run f16-all "$T" "$rep" REBAR_RS_F16=1
    run f16-matvec "$T" "$rep" REBAR_RS_F16=1 RB_F16_MATMAT=0
  done
done
