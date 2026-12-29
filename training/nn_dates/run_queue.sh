#!/bin/bash
# Generation + training chain for the date/time/number/unit tagger. Run by the
# rebar-nn-dates user unit only after the busy rebar units are inactive, under the heavy lock.
# Fails loudly: Dory must answer on DORY_URL and the served e5-small-v2 ONNX must exist in ENC_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D="${NN_DATES_DIR:-/data/agent-work/tmp/nn_dates}"
ENC_DIR="${ENC_DIR:-/data/agent-work/tmp/models_onnx_e5small}"
mkdir -p "$D"
python3 "$HERE/gen_data.py" --n "${N_ROWS:-4000}" --out "$D/train.jsonl" --heldout-out "$D/heldout.jsonl"
python3 "$HERE/train_head.py" --encoder-dir "$ENC_DIR" --train "$D/train.jsonl" \
  --heldout "$D/heldout.jsonl" --exam "$HERE/exam.jsonl" --out-dir "$D/run"
