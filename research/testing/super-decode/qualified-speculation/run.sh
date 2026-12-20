#!/usr/bin/env bash
# Finding 10 (qualified speculation) on the real Rebar decoder.
# CPU only: the default decoder-rs build, no GPU feature, no model server.
# RB_THREADS=1 keeps the measurement stable on a loaded machine; counts do
# not depend on it. TMPDIR is outside the worktree as the task requires.
set -euo pipefail

WT=/data/agent-work/wt-test-superdecode-qual
DUMP=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
OUT=$WT/research/testing/super-decode/qualified-speculation
export TMPDIR=/data/agent-work/tmp
export RB_THREADS=1

cd "$WT/decoder-rs"
cargo build --release --bin qualbench

BIN=$WT/decoder-rs/target/release/qualbench
cd "$WT"

# Margin grid: reject baseline plus five taus.
"$BIN" "$DUMP" "$OUT/prompts" 96 8 0.1,0.2,0.3,0.5,0.7 > "$OUT/qualbench.tsv"

# Bounds: tau=0 is the reject control, tau=1 branches at every non-certain
# margin, tau=2 branches at every mismatch.
"$BIN" "$DUMP" "$OUT/prompts" 96 8 0,1.0,2.0 > "$OUT/qualbench-bounds.tsv"

# Marginal cost of a verify row (timing is indicative under load).
"$BIN" "$DUMP" rowcost "$OUT/prompts/07-tool-template.txt" 50 > "$OUT/rowcost.tsv"

python3 "$OUT/summarize.py" "$OUT/qualbench.tsv" "$OUT/metrics.json" > "$OUT/summary.md"
python3 "$OUT/summarize.py" "$OUT/qualbench-bounds.tsv" "$OUT/metrics-bounds.json" > "$OUT/summary-bounds.md"
