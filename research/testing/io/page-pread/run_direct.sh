#!/usr/bin/env bash
# Direct-I/O rerun after adding an explicit page-cache drop before every run.
set -u
cd "$(dirname "$0")"
export TMPDIR=/data/agent-work/tmp
mkdir -p direct_rerun
cmd="python3 bench_pread.py --target-mib 256 --repeats 2 --modes direct --outdir direct_rerun"
{
  echo "date=$(date -Is)"
  echo "cwd=$(pwd)"
  echo "TMPDIR=$TMPDIR"
  echo "\$ $cmd"
} >> commands.log
$cmd > direct_rerun/run_stdout.log 2> direct_rerun/run_stderr.log
rc=$?
echo "exit=$rc" >> commands.log
exit $rc
