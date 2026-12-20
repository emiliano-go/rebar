#!/usr/bin/env bash
# Pool-internal counters for each variant: per-worker busy time, caller join
# wait, claims, parks. max_over_mean and join/busy are within-run ratios, so
# they survive the machine's background load better than wall time does.
# usage: run_stats.sh <reps> <out.tsv> '<name>=<env>' ...
set -u
WT=/data/agent-work/wt-test-superdecode-dispatch
BIN=$WT/decoder-rs/target/release/bench
MODEL=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
PREFILL=${PREFILL:-256}
DECODE=${DECODE:-8}
reps=$1; out=$2; shift 2
: > "$out"
for rep in $(seq 1 "$reps"); do
  for cfg in "$@"; do
    name=${cfg%%=*}; envs=${cfg#*=}
    [ "$name" = "$cfg" ] && envs=""
    # shellcheck disable=SC2086
    line=$(env $envs RB_STATS=1 "$BIN" "$MODEL" "$PREFILL" "$DECODE" 2>&1 >/dev/null | grep '^pool-stats')
    printf '%s\t%s\t%s\n' "$name" "$envs" "$line" >> "$out"
  done
done
