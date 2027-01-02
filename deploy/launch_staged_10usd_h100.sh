#!/usr/bin/env bash
# Staged $10 H100 WSD Training Run #1 for REBAR 350M Graph-Bound Writer.
#
# Usage (on H100 pod after syncing repo + /data/writer_fim_math):
#   bash deploy/launch_staged_10usd_h100.sh
#
# Includes:
#   - WSD learning-rate schedule (--lr-schedule wsd)
#   - FIM Code + NL->SymPy corpus mixing (--extra-data-dir /data/writer_fim_math)
#   - torch.compile fused 3D GPU batching (--compile --batch-size 64)
#   - Early step-500 checkpoint verification & cost-capped step budget (~$10)
set -euo pipefail

REPO_DIR="${REBAR_DIR:-/workspace/rebar}"
DATA_DIR="${REBAR_DATA_DIR:-/data/writer_350m}"
EXTRA_DATA_DIR="${REBAR_EXTRA_DATA_DIR:-/data/writer_fim_math}"
OUT_DIR="${REBAR_OUT_DIR:-/workspace/checkpoints/writer_350m_wsd_run1}"
RESUME_CKPT="${REBAR_RESUME_CKPT:-models/writer_350m/writer_350m_weights.pt}"

# ~$10 budget on 1x H100 (~$2.69/hr -> ~3.5 hrs, ~30,000 steps at batch 64)
MAX_STEPS="${REBAR_MAX_STEPS:-30000}"
BATCH_SIZE="${REBAR_BATCH_SIZE:-64}"
SAVE_EVERY="${REBAR_SAVE_EVERY:-500}"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

echo "=== REBAR 350M Staged \$10 H100 WSD Run #1 ==="
echo "  Data:       ${DATA_DIR}"
echo "  Extra data: ${EXTRA_DATA_DIR}"
echo "  Resume:     ${RESUME_CKPT}"
echo "  Out dir:    ${OUT_DIR}"
echo "  Steps:      ${MAX_STEPS} (batch=${BATCH_SIZE}, save_every=${SAVE_EVERY})"

exec env PYTHONPATH=. uv run python deploy/h100_train_350m.py \
  --data-dir "${DATA_DIR}" \
  --extra-data-dir "${EXTRA_DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --init-weights "${RESUME_CKPT}" \
  --lr-schedule wsd \
  --batch-size "${BATCH_SIZE}" \
  --steps "${MAX_STEPS}" \
  --save-every "${SAVE_EVERY}" \
  --compile
