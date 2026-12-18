#!/usr/bin/env bash
# The copy-prior intent arm: v3d continued 1,500 steps with the OOV mix and a
# softened hardwired copy table (copy-ngram 4, copy_beta started at 4 instead
# of the built-in 30).
#
# Measured 18/12/2026 with eval_intent_batched.py on every row (production
# path: tail after the last " >> " marker, then normalise):
#
#   set                 rows   v3d    arm    note
#   val                 1478   93.0   95.9   McNemar p<1e-4, 67 gained / 25 lost
#   val_oov              160    1.9    2.5   +0.6 is inside noise at this n
#   val_identity clean   102   78.4   79.4   clean = text not in train.jsonl
#   val_oov_edit          60   10.0    3.3   REGRESSION; values copied 6 -> 2
#
# The honest reading: the copy table buys about three points of in-distribution
# exactness and does not move novel-value copying. val_oov was the set used to
# choose the recipe, so its +0.6 is selection, not evidence; val_identity and
# val_oov_edit were not used for selection and are the more honest generalisation
# rows, where one improved and one regressed.
#
# Data provenance (all training splits, no test answers):
#   base       /data/ornith-byte/intent/train.jsonl      28,087 rows
#   oov        /data/ornith-byte/intent/train_oov.jsonl   2,800 rows
#   warm start /data/ornith-byte/rebar8_intent_v3d.pt     2,400 steps
# Leakage audit (training/holdout_audit.py): val vs train text overlap 0%,
# val_oov vs train_oov text 0% / target 0%, val_oov_edit vs train_oov 0%,
# val_identity 36.2% text overlap and is reported only on its 102 clean rows.
#
# The checkpoint is not committed (checkpoints live under /data):
#   /data/agent-work/wt-bench-train/arms/armB2.pt
#   file sha256 cf2c860c6a7be9a0a341..., model weights_sha256 0d6d81c75e6f3a92...
#
# Usage: training/recipes/bench_arm.sh [out-dir]
# Needs the GPU interpreter for torch; every path can be overridden.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-/home/eclipse/.venvs/rebar-gpu/bin/python}
DATA=${DATA:-/data/ornith-byte/intent}
BASE=${BASE:-/data/ornith-byte/rebar8_intent_v3d.pt}
OUT=${1:-/data/agent-work/wt-bench-train/arms}
TMPDIR=${TMPDIR:-/data/agent-work/tmp}
export TMPDIR REBAR_TOTEM=0

mkdir -p "$OUT"
ARM="$OUT/armB2.pt"

# 1. Train. 1,500 steps at batch 8 x 1,024 bytes, lr 5e-5, from the shipped arm.
#    The mix is 60% base full-target streams, 25% OOV value-only and 15% OOV
#    target-body streams; the copy table sees the whole sequence.
"$PY" -u "$REPO/training/train_intent.py" \
  --steps 1500 --batch 8 --seq 1024 --lr 5e-5 --device cuda \
  --ckpt "$BASE" --copy-ngram 4 --copy-beta-init 4 \
  --data "$DATA" --oov-data "$DATA" \
  --oov-share 0.25 --oov-full-share 0.15 --window 1024 --carry 1024 \
  --save-every 250 --val-every 500 --tag armB2 \
  --out "$ARM" --runlog "$OUT/runs.jsonl"

# 2. Score it on the held-out sets. Each report keeps every row's detail, so a
#    later run can be paired against it.
for set in val val_oov val_identity val_oov_edit; do
  "$PY" "$REPO/training/eval_intent_batched.py" \
    --ckpt "$ARM" --val "$DATA/$set.jsonl" --limit 0 --batch 32 --device cuda \
    --quiet --out "$OUT/armB2_$set.json"
done

# 3. The identity set is 36% contaminated by training text; score the clean cut.
"$PY" "$REPO/training/holdout_audit.py" \
  --val "$DATA/val_identity.jsonl" --train "$DATA/train.jsonl" \
  --out "$OUT/val_identity_clean.jsonl"
"$PY" "$REPO/training/eval_intent_batched.py" \
  --ckpt "$ARM" --val "$OUT/val_identity_clean.jsonl" --limit 0 --batch 32 \
  --device cuda --quiet --out "$OUT/armB2_val_identity_clean.json"
