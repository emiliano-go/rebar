# Experiments

## Test plan
1. Build a self-speculative draft by running only the first 2 of 8 layers, then verify with all 8. Measure acceptance and end-to-end speedup at k=4/8/16. The draft cost must be <25% of a full step for the arithmetic to close.
2. If acceptance stays below 70%, stop. The model from the measurements is speedup ~ (accepted tokens per verify) / (1 + draft cost x k); at 54% acceptance and a half-cost draft there is no win.
3. Test speculation at batch 1 only. At batch >1, adding requests is a strictly better use of the same weight read.
4. Keep `step_all`/snapshot/rollback untouched; any experiment is a standalone harness change.

## Lightweight CPU experiment (run in this scan)

Command:

```bash
cd /home/eclipse/Documents/GitHub/rebar
for k in 8 32 64; do
  taskset -c 0-7 env RB_THREADS=8 \
    ./decoder-rs/target/release/specbench models/rebar-intent-v3d.pt.rs.bin 128 $k
done
```

Results: 0.52x (k=8), 0.45x (k=32), 0.43x (k=64); streams byte-identical; 45 accepted of 83 iterations at k=8. This confirms the header's verdict on this host: prompt lookup is not a win for this model.
