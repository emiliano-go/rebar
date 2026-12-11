#!/bin/bash
# Run a heavy job (training / sweep / eval) inside a systemd scope with a
# memory ceiling, behind a single-flight flock so heavy jobs never run
# concurrently. Born of the 10/12/26 host freeze: sweep + training +
# eval follower + a ballooned service thrashed 39GB of swap and the
# machine hung. A job that exceeds its ceiling is killed by systemd -
# contained failure, never a frozen host.
#
# Usage: HEAVY_MEM=10G scripts/heavy-run.sh <command...>
#   HEAVY_MEM     systemd MemoryMax for the scope (default 10G)
#   HEAVY_LOCK    lockfile path (default /data/ornith-byte/heavy.lock);
#                 "none" skips locking (for the eval follower, whose own
#                 scope cap bounds it while training holds the lock)
set -u
MEM="${HEAVY_MEM:-10G}"
if [ "${HEAVY_LOCK:-1}" != "none" ]; then
  exec 9>"${HEAVY_LOCK:-/data/ornith-byte/heavy.lock}"
  flock 9
fi
exec systemd-run --user --scope --collect \
  -p "MemoryMax=$MEM" -p "MemorySwapMax=2G" -p "CPUQuota=1200%" -- "$@"
