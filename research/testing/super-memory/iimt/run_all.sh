#!/usr/bin/env bash
# Reproduce every IIMT test and benchmark. CPU only, no model servers.
# Usage: TMPDIR=/data/agent-work/tmp bash run_all.sh
set -u
export TMPDIR=${TMPDIR:-/data/agent-work/tmp}
cd "$(dirname "$0")"
mkdir -p results

run() {
    local name=$1
    shift
    echo "=== ${name}: $*"
    "$@" 2>&1 | tee "results/${name}.log"
    local rc=${PIPESTATUS[0]}
    echo "exit=${rc}"
    return "${rc}"
}

fail=0
run unittest python3 -m unittest -v test_iimt || fail=1
run synthetic python3 bench_synthetic.py --out results --latency || fail=1
run lme python3 bench_lme.py --out results || fail=1
echo "run_all exit=${fail}"
exit "${fail}"
