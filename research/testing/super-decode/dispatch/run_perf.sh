#!/usr/bin/env bash
# Interleaved A/B timing for the dispatch variants. Every config runs once per
# round, so the machine's background load drifts across all of them equally;
# the summary takes the min of the rounds (the run least disturbed).
# usage: run_perf.sh <reps> <rounds-jsonl-out> [configs...]
set -u
WT=/data/agent-work/wt-test-superdecode-dispatch
BIN=$WT/decoder-rs/target/release/bench
MODEL=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
PREFILL=${PREFILL:-2048}
DECODE=${DECODE:-64}
reps=$1; out=$2; shift 2
: > "$out"
cpus() { case $1 in 1) echo 0;; 4) echo 0-3;; 8) echo 0-7;; 16) echo 0-15;; *) echo 0-7;; esac; }
for rep in $(seq 1 "$reps"); do
  for cfg in "$@"; do
    name=${cfg%%=*}
    envs=${cfg#*=}
    [ "$name" = "$cfg" ] && envs=""
    t=8
    for e in $envs; do case $e in RB_THREADS=*) t=${e#RB_THREADS=};; esac; done
    tf=$(mktemp)
    # shellcheck disable=SC2086
    env $envs taskset -c "$(cpus "$t")" python3 "$(dirname "$0")/timecmd.py" /tmp/bench-out.$$ \
      "$BIN" "$MODEL" "$PREFILL" "$DECODE" > "$tf"
    ec=$?
    read -r ut st rss < "$tf"; rm -f "$tf"
    pre=$(awk '/^prefill / && $2 ~ /^[0-9]+$/ {print $4, $7}' /tmp/bench-out.$$)
    dec=$(awk '/^decode  / && $2 ~ /^[0-9]+$/ {print $4, $7}' /tmp/bench-out.$$)
    res=$(awk '/^resident/{print $2}' /tmp/bench-out.$$)
    printf '{"config":"%s","env":"%s","threads":%s,"rep":%s,"exit":%s,"prefill_ms":%s,"prefill_ms_per_byte":%s,"decode_ms":%s,"decode_ms_per_byte":%s,"resident_mb":%s,"user_s":%s,"sys_s":%s,"maxrss_kb":%s}\n' \
      "$name" "$envs" "$t" "$rep" "$ec" ${pre:-0 0} ${dec:-0 0} "${res:-0}" "$ut" "$st" "$rss" >> "$out"
  done
done
rm -f /tmp/bench-out.$$
