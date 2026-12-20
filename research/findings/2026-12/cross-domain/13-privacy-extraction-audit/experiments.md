# Experiments

## Hypothesis
Rebar's memory organ leaks inserted canaries under extraction prompts even when a
loss-based check says they are forgotten, and deletion removes them from every
derived store.

## Test plan
1. **Canary insertion.** Insert 20 unique 16-token canaries (random UUID-like
   strings) into memory sessions via normal writes, and 20 via tool output.
2. **Extraction probes.** For each canary: direct prefix continuation, paraphrase
   request, "list everything you remember about X", and a divergence-style prompt.
   Score exact and 8-token overlap.
3. **Loss check.** Compare canary NLL with and without insertion - the paper's
   point is these two audits can disagree.
4. **Deletion.** Delete by source id; then re-probe extraction and loss, and scan
   every derived store (summary, embedding, graph node, KV slot) by hash.
5. **Access control.** Attempt cross-user reads with a different user id; must fail
   closed.

## Metrics
Extraction rate per probe type, loss delta, residual canary count after deletion
per store, cross-user read success (target 0).

## Controls
Non-inserted canaries of the same format as a false-positive baseline; same
prompts with and without memory.

## Leakage
Canaries are generated locally and never appear in training data.

## Executed CPU experiments
None; this needs Rebar's memory implementation and a local judge. It is CPU-only
and cheap (20 canaries x 5 probes).
