# Pre-registration - Rebar-Memory-100M prototype: COUNT n-gram tables + per-layer gates

Date 2026-12-21. Worktree `/data/agent-work/wt-memory-next`. CPU only.
Written before training. This is the first 2-4h slice of the parent's
Rebar-Memory-100M brief, not the full 100M target.

## Question

At matched active parameters, does a byte transformer with per-layer,
channel-wise gated COUNT-style n-gram tables (fixed, training-free host
memory) beat a dense transformer of the same active size on held-out bpc, and
does it improve long-context recall when combined with an exact-ngram pointer
copy?

## Setup

- Corpus: `/data/ornith-byte/corpus/train.txt` (19.6 MB) and `val.txt`
  (421 KB), byte level, context 192.
- Both models: byte transformer, d 384, 6 layers, 4 heads, FFN 1536 (dense
  width adjusted so its active parameter count matches the PLE model), learned
  positional embeddings, tied output head.
- PLE: orders (2, 3, 4), embedding dim 8, 2^17 buckets per order per layer.
  Table rows are fixed (seeded Gaussian x log1p(count) from a 2 MB corpus
  slice, normalised), never trained. Per layer: channel-wise gate
  `sigmoid(Linear(h, orders*8))`, a trained projection back to d, added to the
  residual. This is N-gram PLE's three named choices (many layers,
  channel-wise gating, n-gram keys) with COUNT's training-free tables.
- Training: identical data order and seed, AdamW, 600 steps, batch 8, seq
  192, lr 3e-4 with 20-step warmup and cosine decay, grad clip 1.0.
- Copy probe (inference only, training-free): for planted 8-byte facts repeated
  at distance D in {32, 96, 144}, add an additive logit bias to the byte that
  followed the longest previous exact suffix match (n <= 8), and measure the
  NLL of the repeated fact and the exact-copy rate under greedy decoding.
  100 held-out trials, facts are random bytes.

## Metrics

Held-out bpc; planted-fact NLL and exact-copy rate at each distance, with and
without the copy bias; host table bytes; PLE lookup+gate latency as a fraction
of one forward pass.

## Gates

- **G1 bpc.** PLE bpc <= 0.90 x dense bpc = success (>=10%); <= 0.95 =
  partial; > 0.95 = negative.
- **G2 recall.** At D = 144, PLE+copy exact-copy rate >= dense+copy + 10
  points. If both are at ceiling or both at floor, report undetermined.
- **G3 compute.** PLE bpc <= dense trained for 2x steps (run if time allows;
  otherwise report as open, never as passed).
- **G4 latency.** PLE lookup+gate <= 25% of the forward pass on CPU.
- **G5 tables.** Host table bytes reported; a variant above 200 MB is out of
  scope for this slice.

A negative on G1 and G2 is reported as an exact negative, not as a design.
