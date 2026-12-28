#!/usr/bin/env bash
# Run the T1 matrix sequentially: train, evaluate on frozen held-out splits, then summarize.
# Usage: DATA=/data/agent-work/input-head-data training/graph/run_t1.sh [ROOT] [DEVICE]
# Data is read, never generated here: DATA must hold meta.json with per-split sha256 and
# <split>.jsonl files (the layout of training/graph/dataset.py; confirm against its manifest).
# Re-running resumes each run from its latest checkpoint and skips runs with a finished eval.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-/home/eclipse/Documents/GitHub/rebar/.venv/bin/python}"
ROOT="${1:-/data/agent-work/graph-t1}"
DEVICE="${2:-cuda}"
cd "$REPO"
DATA="${DATA:-/data/agent-work/input-head-data}"
if [ ! -f "$DATA/meta.json" ]; then
  echo "no dataset at $DATA (expected meta.json + split files); nothing was generated" >&2
  exit 1
fi
mkdir -p "$ROOT/runs"
for cfg in configs/graph/t1/*.json; do
  name="$(basename "$cfg" .json)"
  binding="$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["binding"])' "$cfg")"
  run="$ROOT/runs/$name"
  if [ "$binding" != "grammar" ]; then
    echo "SKIP $name: binding $binding has no training loss yet" | tee -a "$ROOT/runs/skipped.log"
    continue
  fi
  if [ -f "$run/eval_heldout_family.json" ]; then echo "DONE $name"; continue; fi
  "$PY" -m training.graph.train --config "$cfg" --device "$DEVICE" --resume --data-dir "$DATA"
  loops="$("$PY" -c 'import json,sys;print(",".join(map(str,json.load(open(sys.argv[1]))["eval"]["loops"])))' "$cfg")"
  for split in heldout_schema heldout_family; do
    "$PY" -m training.graph.evaluate --checkpoint "$run/latest.pt" --split "$split" \
      --data-dir "$DATA" --loops "$loops" --device "$DEVICE" --out "$run/eval_$split.json"
  done
done
"$PY" -m training.graph.summarize "$ROOT/runs" --out "$ROOT/results.md"
