#!/usr/bin/env bash
# Paired generalization + heldout arms for the multiview improvement.
# Correctness arms only: latency is characterized by the full-500 pair.
# Usage: run_variants.sh <arm-tag>   (e.g. on3)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../../.." && pwd)
cd "$WT" || exit 1
source "$HERE/env.sh"
TAG=${1:?arm tag}
OUT=$HERE/runs
run() {
  name=$1; mv=$2; shift 2
  echo "=== $(date -Is) START $name REBAR_MULTIVIEW=$mv :: $*"
  if [ "$mv" = "on" ]; then
    REBAR_MULTIVIEW=1 python3 tool_system/qa_bench.py --workers 8 --judge local "$@"
  else
    python3 tool_system/qa_bench.py --workers 8 --judge local "$@"
  fi
  echo "=== $(date -Is) EXIT $name rc=$?"
}
# heldout: the stable 20% split, both arms
run "held-base-$TAG" off --split heldout --work /data/agent-work/tmp/mv-held-base \
  --out "$OUT/held-base.json"
run "held-$TAG" on --split heldout --work "/data/agent-work/tmp/mv-held-$TAG" \
  --out "$OUT/held-$TAG.json"
# masked and shuffled: a deterministic type-balanced 100-case slice, both arms
for variant in masked shuffled; do
  run "$variant-base-$TAG" off --variant "$variant" --sample 100 \
    --work "/data/agent-work/tmp/mv-$variant-base" \
    --out "$OUT/$variant-base.json"
  run "$variant-$TAG" on --variant "$variant" --sample 100 \
    --work "/data/agent-work/tmp/mv-$variant-$TAG" \
    --out "$OUT/$variant-$TAG.json"
done
echo "=== ALL DONE $(date -Is)"
