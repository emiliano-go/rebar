# 15 - Band-fused memory scoring: retrieval as a by-product of the weight sweep

**Claim.** Decode already streams every weight band on every step. A memory query
that projects the current hidden state into a memory-key space can ride the same
band sweep as an extra row: the weight tile is loaded once, and the memory-key
tile can be laid out beside it. Retrieval then costs no additional weight
traffic, and the memory key matrix can live in capacity the model already has
(the 790k-param pool or the dormant slow path).

**Why this is not incremental.** Existing memory retrieval is a separate index
lookup before decode. This moves retrieval *inside* the decode sweep and prices
it in the same currency as weights. It combines three literatures that do not
usually meet: row-packed CPU decode, memory-key indexing, and MoE capacity
reallocation. The claim is not "a better index"; it is "the index is free when
the decoder is already streaming the band".

**Cross-domain inputs.**
- `super-decode/01` row-packed band sweeps: one weight pass serves up to 8 rows;
  the pass count is `ceil(rows/8)`, so one extra row in an underfilled block is
  nearly free.
- `super-decode/03` regime-gated speculation: after packing the step is
  compute-bound; extra rows cost compute, not weight traffic. A memory row is a
  cheap row until the block fills.
- `super-decode/07` negative levers: KV compression and RSS cuts do not pay;
  the win must come from weight reuse, not memory savings.
- `super-transformers` measured facts: the pool is 25.7% of parameters and
  nearly redundant on ordinary text (expert-off KL .001-.017); the slow path is
  dormant on ordinary text and has exact low-rank zeros. That is the capacity
  the memory keys could occupy.
- `super-memory` finding 13: pool recall is the bottleneck. A free scoring pass
  can afford to score many more memory keys per token than a separate index can.
- `2609.32049` EngramRAG: usage-weighted topology and graph edges improve
  temporal/multi-session recall; a fused scorer can update edge weights from
  the same pass.

**Mechanism.**

```
For each band b in the decode sweep:
  load W_b                      # weights, already required
  load K_b                      # memory keys, laid out beside W_b (same band)
  for each session row r:       # existing rows
      a_r += W_b @ x_r
  for the memory row m:         # one extra row
      q = P_b @ h_r             # memory query projection
      s = q @ K_b               # score all keys in this band
  top-k keys across bands -> memory records -> evidence rows for next step
```

- The memory row uses one of the 8 slots in the block. At 8 session rows plus 1
  memory row, the block is 9 rows -> 2 sweeps, which doubles the sweep count; at
  7 session rows plus 1 memory row, it stays 1 sweep. The scheduler should place
  the memory row in the tail block, not create a new block.
- `K_b` is a learned or constructed projection from memory record embeddings to
  the band layout. If it is learned, its weights are part of the memory budget,
  not free; if it is a random projection or a copy of existing embeddings, it is
  free but weaker.
- Top-k over bands is approximate; exactness requires a second pass over the
  shortlisted keys, which is cheap because the shortlist is small.
- The memory row can also write: a single extra row computes a write vector into
  a per-band slot, giving a read/write memory at one row of cost.

**Expected gain.** Latency: if the memory row fits in an underfilled block, the
marginal weight traffic is zero and the retrieval matvec disappears from the
critical path; a 5-15% end-to-end cut is plausible in the multi-session regime,
consistent with BAES's measured 28% modeled cut from KV plus overlap. Accuracy:
only if the freed budget is spent on deeper retrieval or more keys; a 2-5 point
MS gain is speculative. This candidate is not a proven accuracy win.

**Falsifiable evidence.**
1. In the rowblock prototype, adding one memory row to a block with <=7 session
   rows changes measured time by <5%; adding it to a full block8 doubles the
   sweep (predictable, and a reason to schedule it in the tail).
2. A synthetic associative-recall task: 1k keys, 128-dim, top-1 recall with the
   fused scorer is within 2 points of an exact index at equal bytes.
3. Ablating `K_b` to a random projection drops recall to chance; if not, the
   task is too easy or the hidden state already contains the key.
4. End-to-end: the multi-session LME score at fixed latency rises; if latency
   falls but the score is flat, the candidate is a serving win only (which is
   still worth reporting, but not as a memory breakthrough).

**Risks.**
- The hidden state may not encode a usable memory key; the model was trained for next-byte prediction, not retrieval.
- `K_b` must be stored and streamed; if it is large, the "free" claim is false.
- The extra row can tip a block from 8 to 9 rows and double the sweep; scheduling is the whole game.
- Approximate top-k can miss the gold key; exactness needs a shortlist pass.
- The pool is redundant but not necessarily writable; the dormant-capacity probe (finding 16) found no memory-specific routing, so using it requires training.

**Implementation sketch.** Start in the rowblock prototype: add a synthetic `K_b` of the same band shape, one memory row, and measure time and top-1 recall on a synthetic key-recall task. If the marginal cost is <5% and recall is within 2 points of exact, write a Rust micro-benchmark. No product decoder changes.

**Cycle status.** Cost model positive, accuracy unproven. It is the second-priority larger test after the pairwise verifier in finding 14, because it requires a learned or constructed key projection.
