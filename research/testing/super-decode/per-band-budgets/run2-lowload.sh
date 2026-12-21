#!/usr/bin/env bash
# Second time pass, interleaved over thread counts so host-load drift hits all
# of them equally. Run from this directory; logs are timeB-*.{out,err}.
set -u
cd "$(dirname "$0")"
WT=/data/agent-work/wt-test-superdecode-bands
BIN=$WT/decoder-rs/target/release/bandprof
DUMP=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
TEXT=$WT/decoder-rs/src/model.rs
export TMPDIR=/data/agent-work/tmp
{
  echo "date $(date -Is)"
  echo "uptime $(uptime)"
} >> logs/env.txt
for R in 1 2 3 4 5; do
  for C in 512 2048; do
    for T in 1 2 4 8; do
      RB_BAND_PROFILE=1 RB_THREADS=$T "$BIN" "$DUMP" $C 16 profile "$TEXT" \
        > logs/timeB-c${C}-t${T}-r${R}.out 2> logs/timeB-c${C}-t${T}-r${R}.err
      echo "timeB-c${C}-t${T}-r${R} exit=$?" >> logs/exits.txt
    done
  done
done
{
  echo "date $(date -Is)"
  echo "uptime $(uptime)"
} >> logs/env.txt
echo done
