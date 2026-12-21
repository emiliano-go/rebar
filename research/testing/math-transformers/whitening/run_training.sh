#!/bin/sh
# Matched 1k-step arms for M1. Every run: same init (shipped arm), same batch
# file per seed, same optimizer/schedule/corpus, T=128, B=2, 8 threads.
# One process at a time: the box is shared and parallel runs measured 2-4x
# slower per step.
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/eclipse/Documents/GitHub/rebar/.venv/bin/python}
mkdir -p results/logs
for pair in "base_temp 0" "white_temp 0" "base 0" "white 0" \
            "base_temp 1" "white_temp 1" "base_temp 2" "white_temp 2"; do
  set -- $pair
  arm=$1; seed=$2
  out=results/${arm}_seed${seed}_steps1000.json
  if [ -f "$out" ]; then echo "skip $arm seed $seed (exists)"; continue; fi
  echo "=== $arm seed $seed $(date -Is)"
  $PY train_whitening.py --arm "$arm" --seed "$seed" --steps 1000 \
      --batch 2 --seq 128 --threads 8 --eval-every 250 \
      > "results/logs/${arm}_seed${seed}.log" 2>&1
  echo "exit $? $arm seed $seed $(date -Is)"
done
echo "ALL DONE"
