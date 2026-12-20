# Experiments

## Test plan
1. None this cycle for the architecture itself; it requires training, which is out of scope.
2. The only cheap measurement is a bound: profile the attention share of prefill at window 128 vs 2048. If attention is under ~15% at 2048, even a perfect linear-attention replacement cannot pay for a checkpoint change.
3. If a future cycle allows training, revisit direct-access attention for byte-level models, where the vocabulary is small and the address space is cheap.

## Lightweight CPU experiment (not run)
No run is possible without a second checkpoint. The existing window-128 dump is the only arm; the 2048 arm would need its own weights. Recorded as a bound-only finding.
