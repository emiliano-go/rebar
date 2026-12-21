#!/usr/bin/env bash
# Sequential arm runs for the AnyOrderByte ablation. CPU only.
# Usage: ./run_arms.sh <out-dir> <steps> <length> <batch> <threads> <seed> [arms...]
set -u
OUT=${1:?out dir}; STEPS=${2:-400}; LEN=${3:-96}; BATCH=${4:-6}
THREADS=${5:-4}; SEED=${6:-0}; shift 6 || true
ARMS=${*:-"baseline mixed nofinetune bidironly"}
PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for arm in $ARMS; do
  echo "=== $arm seed=$SEED steps=$STEPS len=$LEN batch=$BATCH threads=$THREADS $(date -Is)"
  TMPDIR=/data/agent-work/tmp "$PY" -u "$HERE/anyorder_train.py" \
    --arm "$arm" --steps "$STEPS" --length "$LEN" --batch "$BATCH" \
    --threads "$THREADS" --seed "$SEED" --eval-every 100 --val-windows 128 \
    --out "$OUT" >> "$OUT/$arm-s$SEED.log" 2>&1
  echo "=== exit $arm: $? $(date -Is)"
done
