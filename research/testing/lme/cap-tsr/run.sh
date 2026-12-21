#!/usr/bin/env bash
# Reproduce the CAP/TSR measurement on saved LME rows.
# CPU-only, no model servers, no GPU, no LME test-time lookup.
#
#   TMPDIR=/data/agent-work/tmp bash research/testing/lme/cap-tsr/run.sh
#
# Step 1 regenerates the pool (base and CAP) and writes:
#   rows_base.jsonl.gz, rows_cap.jsonl.gz        saved candidate rows
#   pool_summary.json                            pool recall / prior r@k
#   $TMPDIR/cap-tsr-cache/pool_{base,cap}.npz     full-pool feature cache
# Steps 2-5 train and evaluate TSR; step 6 analyses CAP's contribution.
set -eu
cd "$(git rev-parse --show-toplevel)"
export TMPDIR="${TMPDIR:-/data/agent-work/tmp}"
mkdir -p "$TMPDIR"
R=research/testing/lme/cap-tsr

echo "== 1/6 pool generation"
python3 "$R/poolgen.py" --out "$R/pool_summary.json"

echo "== 2/6 TSR base, em labels"
python3 "$R/tsr.py" --tag base --label em --perm --out "$R/tsr_base_em.json"

echo "== 3/6 TSR base, judge labels"
python3 "$R/tsr.py" --tag base --label judge --out "$R/tsr_base_judge.json"

echo "== 4/6 TSR cap, em labels"
python3 "$R/tsr.py" --tag cap --label em --perm --out "$R/tsr_cap_em.json"

echo "== 5/6 TSR cap, judge labels"
python3 "$R/tsr.py" --tag cap --label judge --out "$R/tsr_cap_judge.json"

echo "== 6/6 CAP contribution analysis"
python3 "$R/cap_analysis.py" --out "$R/cap_results.json"
