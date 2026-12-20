# Token-addressable memory, not recurrent compression, carries fact recall

Status: synthesis of 4 papers + 1 CPU toy experiment.
Themes: KV/context compression, linear attention/state space, hybrid memory, test-time training.

## Cross-paper findings

1. **In hybrids, recall lives in full-attention KV, not in the recurrent state.**
   `2609.33093` swaps memory substrates before the query. In a pure GDN model the
   recurrent-state swap recovers essentially the full donor effect; in a near-matched
   hybrid, recurrent/local replacement recovers "less than 1%", KV replacement
   "over 99%". Across Qwen3.5-4B conditions the split is 0.2-3.6% vs 96-100%.
2. **Recurrent memory degrades with load, not with distance.**
   Same paper: K=1 -> 16 active associations costs roughly 30-40 points of recall;
   moving the query from 128 to 1024 tokens at fixed K=4 costs only a modest decline.
   Overlapping later writes are causal: aligning a distractor's write key with the
   target lowers the target margin by 0.27-0.44 logits.
3. **The write rule changes selectivity, not capacity.**
   GDN's delta rule stayed below a 2% non-target break rate through K=32; GLA-340M
   exceeded the 5% criterion from low load onward (`2609.33093` §4.2).
4. **Memory is a lifecycle, not a cache.**
   `2610.21165` formalizes compute-active vs compute-inactive memory and the
   operators write / offload / recall / retrieve-and-inject / materialize / evict /
   consolidate / forget, with a budgeted cost model. Evaluation must report write,
   retrieval, update and forgetting separately, not one final answer.
5. **The KV-cost argument does not bind at Rebar's scale.**
   `2609.30854` derives a three-regime structure: below a hardware-dependent
   crossover, weight traffic dominates and KV compression buys almost nothing;
   paging and prefix sharing are lossless. A 3.08M model has a tiny KV cache, so
   addressable memory is cheap; the usual long-context compression trade-off is not
   the constraint. The constraint is interference and write quality.

## Contradiction and resolution

`2610.05484` (uTTT) argues that a shared bounded fast-weight memory can match or beat
full attention's per-token loss, with RULER 15.46 at 124M against 16.52 for the
full-attention Transformer. `2609.33093` shows that in hybrids the recurrent state is
not what carries recalled identity. Both can be true: bounded state is good for
integrating context, bad for exact identity recall. Rebar needs addressable slots for
LME-style facts and a bounded recurrent path for cheap context integration.

## Candidate mechanism for Rebar

**Addressable slot memory + delta-rule writes + provenance.**

- Slots: 64-256 entries of 32 dims (fits a 3M budget), each `{key, value, source,
  valid_time, taint}`.
- Write: content-addressed key (hash of the normalized span), delta-rule correction
  `S <- S + (v - S k) k^T` for selectivity, gated by a write-confidence scalar.
- Read: per-layer query -> cosine top-k over slots -> cross-attention into the
  residual stream through a small head (value + provenance embedding).
- Update: a new write that conflicts with an existing key triggers adjudication
  (see `06-write-time-memory-revision`), not silent overwrite.
- Evict: only on conflict, taint or an explicit budget rule; never by recency alone.

Expected effect: **LME large positive** (identity recall is exactly what recurrent
state loses), **BFCL moderate** (multi-turn state and evidence tracking), **cost
small** (KV is cheap at 3M params). Risks: interference at high slot load, stale
values, and the organ becoming a second attention that the fusion ignores. Mitigate
with the attribution protocol in `09-fast-weight-attribution`.

## Executed CPU experiment

`e1b_assoc_recall.py` (numpy, d=64, 100 trials, 1-cosine error) compares an additive
outer-product state, a delta-rule state at two step sizes, and an explicit KV
readout on K key-value pairs:

| K | additive | delta (lr 1) | delta (lr .5) | KV |
|---|---|---|---|---|
| 4 | 0.022 | 0.012 | 0.014 | 0.000 |
| 16 | 0.098 | 0.071 | 0.071 | 0.000 |
| 64 | 0.288 | 0.326 | 0.256 | 0.000 |
| 128 | 0.420 | 0.554 | 0.427 | 0.000 |
| 256 | 0.552 | 0.754 | 0.622 | 0.000 |

Read: explicit KV is exact at every load; recurrent states degrade steadily; the
delta rule helps at low-to-mid load but at lr=1 is *worse* than additive at high
load (its correction overwrites other associations when keys are non-orthogonal).
This is consistent with the paper's load-driven degradation and argues for a
step-size/gate learned per slot rather than a fixed delta rule.

## What would falsify this

If an LME ablation shows that adding addressable slots does not beat increasing
recurrent-state size at equal parameters, the addressability hypothesis is wrong
for Rebar's scale.
