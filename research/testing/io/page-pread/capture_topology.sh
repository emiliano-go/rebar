#!/usr/bin/env bash
# Read-only topology capture. Every command's exit code is recorded.
set -u
cd "$(dirname "$0")"
exec > topology.txt 2>&1
run() {
  echo "\$ $*"
  "$@"
  echo "exit=$?"
  echo
}
echo "date=$(date -Is)"
echo "host=$(hostname)"
echo "kernel=$(uname -a)"
echo "nproc=$(nproc)"
echo "page_size=$(getconf PAGE_SIZE)"
echo
run lsblk -o NAME,TYPE,SIZE,ROTA,MODEL
run findmnt -T /data -o TARGET,SOURCE,FSTYPE,OPTIONS
run findmnt -T /home -o TARGET,SOURCE,FSTYPE,OPTIONS
run stat -f -c 'statvfs: block_size=%S fundamental=%s' /data
for d in /sys/block/*/queue/logical_block_size \
         /sys/block/*/queue/physical_block_size \
         /sys/block/*/queue/optimal_io_size \
         /sys/block/*/queue/minimum_io_size \
         /sys/block/*/queue/rotational \
         /sys/block/*/queue/nr_requests; do
  if [ -r "$d" ]; then
    echo "$d = $(cat "$d")"
  else
    echo "$d = unreadable"
  fi
done
echo
run blockdev --getss /dev/nvme0n1
run blockdev --getpbsz /dev/nvme0n1
run blockdev --getbsz /dev/nvme0n1
run blockdev --getss /dev/mapper/nvme_data
run blockdev --getpbsz /dev/mapper/nvme_data
if command -v nvme >/dev/null; then
  run nvme list
  run nvme id-ns /dev/nvme0n1
else
  echo "\$ nvme list"
  echo "nvme: command not found (exit 127)"
  echo
fi
run cryptsetup status nvme_data
run cat /sys/class/nvme/nvme0/model
run cat /sys/class/nvme/nvme0/firmware_rev
run cat /sys/class/nvme/nvme0/serial
run cat /proc/loadavg
run free -h
