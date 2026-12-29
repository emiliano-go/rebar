#!/bin/bash
# Generation + training chain for the date/time/number/unit tagger. Run by the
# rebar-nn-dates user unit only after the busy rebar units are inactive, under the heavy lock.
# Fails loudly: Dory must answer on DORY_URL and the served e5-small-v2 ONNX must exist in ENC_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D="${NN_DATES_DIR:-/data/agent-work/tmp/nn_dates}"
PY=/data/agent-work/fast-infer-venv/bin/python
M=/home/eclipse/Documents/GitHub/rebar
ENC_DIR="$D/encoder"
mkdir -p "$ENC_DIR"
ln -sfn "$M/models_onnx/embedder/model.onnx" "$ENC_DIR/model.onnx"
ln -sfn "$M/models/rust/embedder/tokenizer.json" "$ENC_DIR/tokenizer.json"
B=/data/llama-dory/build-cuda/bin
LD_LIBRARY_PATH=$B $B/llama-server -m /data/models/dory2.0/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -ngl 999 -c 4096 --cache-ram 0 --jinja > "$D/dory.log" 2>&1 &
DORY=$!
trap 'kill $DORY 2>/dev/null' EXIT
until [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; do kill -0 $DORY; sleep 3; done
kill -0 $DORY    # the answer must be from our server
$PY "$HERE/gen_data.py" --n "${N_ROWS:-4000}" --out "$D/train.jsonl" --heldout-out "$D/heldout.jsonl"
$PY "$HERE/train_head.py" --encoder-dir "$ENC_DIR" --train "$D/train.jsonl" \
  --heldout "$D/heldout.jsonl" --exam "$HERE/exam.jsonl" --out-dir "$D/run"
