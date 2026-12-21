# 10 - Memory-First: capacity outside the 3M weights

**Status:** candidate, not trained. **Evidence:** paper-grounded (N-gram PLE, Engram, memory-sparsity scaling laws, Looped Delta N-gram) plus the replay of Rebar's own engram design. **Promise:** high.
**Confidence:** medium. **Why not incremental:** it changes where parameters are allowed to live.

## Claim

At 3M parameters the network is capacity-starved, but parameter *count* is not the only capacity budget:
hashed n-gram tables can hold hundreds of megabytes at near-zero FLOPs. Make the tables the model's long-term
memory and the 3M network its address controller.

## Evidence

- N-gram PLE (2612.13575): per-layer n-gram tables read at every LLM layer raise an 11-task average by
  **+5.4 points** over a dense 1B base vs **+0.7** for an equally sized Engram; moving 25% of expert
  parameters into tables matches the all-expert model on a 1B MoE.
- Memory-sparsity scaling laws (2611.37471) put a scaling law on the memory/parameter split.
- Looped Delta N-gram (2612.24932) writes facts forward-only into sparse 1-3-gram rows and reads them back
  by generation-as-address.
- PheromoneLM (2612.00773) shows a fixed-state model with matrix memories can retrieve a passkey within its
  window.
- Rebar already has an `Engram` (orders 2-4, dim 4, 18 bits, one residual site). The shipped arm carries
  no engram weights, so this is a training-time change.

## Mechanism

- Per-layer tables for orders 2-6, 20-24 hash bits, read dimension 8-16, channel-wise gate per layer.
- Hashes over byte ids (Rebar is tokenizer-free, so no tokenizer dependency).
- Frequency-capped writes (a la Looped Delta N-gram) so repeated boilerplate does not saturate rows.
- Table bytes are memory-mapped files, not part of the checkpoint's parameter tensor; the controller
  decides read/write strength.
- Two arms: (a) frozen 3M backbone, train only read/write gates (cheap, decisive); (b) joint training.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| in-domain BPB | -10% to -25% | the tables can memorize what 3M weights cannot |
| LME EM/F1 | +3 to +8pp | only for facts present in memory; unseen facts are unaffected |
| BFCL | +2 to +5pp | canonical tool syntax is highly repeated |
| decode speed | -5% to -20% | random table reads are memory-latency bound on CPU |
| effective capacity | 10-100x the parameter count | tables are bytes, not weights |

## Falsifiable predictions

1. Held-out in-domain BPB falls as a power law in table size up to at least 100MB, with a measurable knee;
   if it saturates at 10MB the "memory-first" premise is wrong.
2. Reading at >=4 layers beats a single site by >=2x at equal table bytes (the N-gram PLE result).
3. With the backbone frozen, the table arm still beats a parameter-matched dense adapter, so the gain is
   memory, not extra weights.
4. No gain on facts that appear nowhere in memory - an honest bound that separates memorization from
   reasoning.

## Implementation sketch

- Python: table module per layer with hash + gate, memory-mapped numpy rows; the existing engram code is the
  starting point.
- Rust: the decoder already indexes engram-style tables; add per-layer table pointers and a gather op. Keep
  rows contiguous for cache locality.

## Risks

- CPU memory bandwidth: hundreds of MB of random reads per byte would dominate decode. Mitigate with small
  read dims, cache-friendly hashing and per-layer locality.
- Tables memorize the training distribution, not the task; a gain on held-out in-domain text may not
  transfer to LME/BFCL.
- Overfitting is the point, but collisions and stale rows need a write policy.
