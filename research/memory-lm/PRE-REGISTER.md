# Rebar-Memory-100M: design + pre-registration

Date 2026-12-21. Own worktree /data/agent-work/wt-realarm-transfer. CPU only.
Sources (all read 2026-12-21): COUNT arXiv 2610.20456; N-gram PLE arXiv
2612.13575; Engram arXiv 2601.07372; Dynamic Engram Zenodo 23803703.

## Design

`active` parameters are the learned transformer + gates. The n-gram tables are
host/SSD state, never in the accelerator working set:

1. Backbone: byte-level pre-norm transformer (RMSNorm, RoPE, SwiGLU, tied
   byte head), sliding-window attention.
2. Host count store: exact n-gram counts for orders 2..5 from a corpus,
   stored as sorted (history, next-byte) occurrence arrays (numpy), so a
   lookup is one `searchsorted` per order and the store is swap-able per
   prompt with no weight change.
3. Per-layer read: at each selected layer the count distribution weights the
   model's own token-embedding rows (COUNT: no learned table parameters) into
   a memory vector `m_t`; the layer adds `sigmoid(W_g x) * W_p m_t`
   (channel-wise gate, N-gram PLE-style). Gate bias starts at -2, so step 0 is
   exactly the dense baseline.
4. Dynamic use: at inference the store can be rebuilt from a prompt/context
   (Dynamic Engram) - same weights, different memory.

Active params = backbone + `sum_layers (d*d proj + d*d gate + d)`.
Table bytes = 9 bytes per stored occurrence (8-byte history + 1-byte next).
FLOPs/token = 2*active for inference, plus O(orders*K*d) for the read.

## POC (this timebox, measured)

Corpus: /data/ornith-byte/corpus (19.6 MB train bytes, 0.42 MB heldout).
Model d=256, 4 layers, 4 heads, ffn=512, seq=256, batch=8, AdamW 1e-3 cosine,
1000 steps, seed 0. Counts for training come from the disjoint first half of
train.bin so the memory never counts the tokens being trained on.

Arms: `dense` (2.69M active) vs `mem` (3.21M active, 4 read sites). A dense
control widened to ffn=672 (3.18M active) is the matched-active-parameter
control if time allows.

Metrics: heldout bpc on val.bin; planted-fact recall at 256/512/1024 context
(the code is planted in context and queried; exact 4-digit match, dense vs
memory-built-from-context); active params, table bytes, tokens/s.

## Pre-registered gates

Success if EITHER
1. heldout bpc >= 10% better than the dense baseline at matched active
   parameters, OR
2. the memory model matches a dense model with >= 2x its active parameters,
   AND planted-fact recall is higher than dense at every context length.

Kill / report as negative if neither holds at the end of the timebox.
Report measured, modeled and open separately; a CPU-scale POC cannot settle
the 100M claim.
