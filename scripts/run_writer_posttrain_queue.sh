#!/usr/bin/env bash
set -euo pipefail

cd /tmp/rebar-writer-20m
export PYTHONPATH=/tmp/rebar-writer-20m
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python
OUT=/home/eclipse/Documents/GitHub/rebar/models/writer_350m

echo "[queue] Waiting for train_350m_writer.py to finish..."
while pgrep -f "train_350m_writer.py" >/dev/null 2>&1; do
    sleep 10
done

echo "[queue] 350M SFT complete. Starting Stage 2: self-correction trajectories..."
"$PY" training/writer/build_self_correction.py --out "$OUT/self_correction.jsonl"

echo "[queue] Starting Stage 3: CodeDPO / SimPO..."
"$PY" training/writer/train_dpo_writer.py --steps 50 --out-dir "$OUT/dpo"

echo "[queue] Starting Stage 4: RLVR GRPO..."
"$PY" training/writer/train_grpo_writer.py --steps 30 --out-dir "$OUT/grpo"

echo "[queue] Starting Stage 5: CQ3 .rbcq export..."
"$PY" training/writer/export_rbcq.py --ckpt "$OUT/latest.pt" --out "$OUT/writer_350m_cq3.rbcq" --bits 3

echo "[queue] ALL POST-TRAINING STAGES COMPLETE!"
