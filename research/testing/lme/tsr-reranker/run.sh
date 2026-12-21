#!/usr/bin/env bash
# Replay the shortlist reranker measurement on saved LME pool rows.
# CPU-only, numpy only, no model servers, no GPU, no LME test-time lookup.
#
#   TMPDIR=/data/agent-work/tmp bash research/testing/lme/tsr-reranker/run.sh
#
# Reads the full-pool feature cache $TMPDIR/cap-tsr-cache/pool_{base,cap}.npz
# written by research/testing/lme/cap-tsr/poolgen.py (not regenerated here).
set -eu
cd "$(git rev-parse --show-toplevel)"
export TMPDIR="${TMPDIR:-/data/agent-work/tmp}"
mkdir -p "$TMPDIR"
R=research/testing/lme/tsr-reranker

run() {
    name=$1; shift
    echo "== $name"
    python3 -u "$R/rerank.py" "$@" --out "$R/$name.json" > "$R/$name.log" 2>&1
    echo "exit=$? $name"
}

run rr_base_em_cert       --tag base --label em    --stage1 cert  --ks 10,25,50 --heldout-k 25
run rr_base_em_cert_k5    --tag base --label em    --stage1 cert  --ks 5       --heldout-k 5
run rr_base_em_prior      --tag base --label em    --stage1 prior --ks 10,25   --heldout-k 25
run rr_base_em_prior_k5   --tag base --label em    --stage1 prior --ks 5       --heldout-k 5
run rr_base_judge_cert    --tag base --label judge --stage1 cert  --ks 10,25   --heldout-k 25
run rr_base_judge_cert_k5 --tag base --label judge --stage1 cert  --ks 5       --heldout-k 5
run rr_base_judge_prior   --tag base --label judge --stage1 prior --ks 10,25   --heldout-k 25
run rr_cap_em_cert        --tag cap  --label em    --stage1 cert  --ks 10,25   --heldout-k 25

python3 "$R/aggregate.py" > "$R/tables.md"
echo "exit=$? aggregate"
