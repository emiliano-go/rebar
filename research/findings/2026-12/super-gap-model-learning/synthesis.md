# Cross-paper synthesis: learning and capacity at 3.08M byte-level parameters

Scan date 2026-12-20. Corpus: 2,185 fresh arXiv records from 40 targeted queries
(`tools/arxiv_harvest.py`) merged with the 983-record byte/architecture corpus of
super-transformers; 200 abstracts scanned in ranked order, 28 papers read in full text
from the prior corpus, and the Rebar-local anatomy already measured in
`research/findings/2026-12/super-transformers/` is reused as the starting point.
Every claim is marked **[M]** when measured locally (numbers under
`research/prototypes/super-gap-model-learning/results/`) and otherwise cites the arXiv ids
that carry it.

The subject is the 3.08M byte-level Rebar decoder: d128/8L/4H/hd32/ffn512/4 experts top-2,
128-byte window plus carry band, LME EM 26.17 / F1 34.97, BFCL 29.07. The question is not
which architecture block to swap (that scan is done and mostly null) but which
*learning signal* could produce a step change in what the same parameter budget knows.

## What the previous scan already fixed [M]

| Fact | Value | Consequence for this scan |
|---|---|---|
| Parameter split | blocks 2.14M (69.5%), pool 790.5k (25.7%), slow path 98.6k, emb 33.3k, head 16.4k | dense depth and the pool are the only large budgets |
| Attention reach | window curve flat after 128 bytes; 32 bytes recover all but 0.08 nats | context beyond the window is not where loss lives |
| Experts | L7 top-2 share .39/.53/.03/.05; expert-off KL 0.001-0.017 | the pool is nearly redundant |
| Activation sparsity | <0.13% below 1e-3 | no free sparse compute |
| int8 | KL 0.0036, 98.1% top-1; `emb` alone 0.0024 | embedding is the fragile tensor |
| Low rank | block matrices destructive at 50%; slow-path matrices exactly redundant | no free rank inside blocks |
| FFN demand | k90 = 35,82,167,218,242,247,224,84 by layer | capacity demand is middle-heavy |

## Ten conclusions

### C1. At 3M, the identified variable is the training distribution, not the block

The controlled re-examination of a 60K-parameter architecture claim found that
depth/width choice alone spans 22.6% of validation loss, more than any architecture
effect it measured (2609.29397). The sibling RLVR study found 52-point run-to-run
spread and format-only controls reproducing most "gains" (2612.04560, in
`small-model-training/13`). Any new Rebar mechanism must therefore be tested as a
*data or objective* change with matched shape and multiple seeds, or it is not
identified. This is why the prototypes in this scan all change the learning signal
while holding the model shape fixed.

### C2. Exact structure is the strongest capacity substitute at the small end

A six-layer harness lifts 0.8-2B models from 17-37% to 75-85% on text-to-SQL, and a
harnessed 1B beats a raw 4B at about a quarter of the latency (2612.27703, in
`small-model-training/10`). On one CPU core with a 1 ms budget, a memory-based hybrid
predicts the next token better than a model five times larger (2612.28930). A
one-layer Universal Transformer with a depth-tracking positional encoding learns
circuit evaluation with 280 parameters and extrapolates to arbitrary depth
(2608.31067). The mechanism in all three: deterministic structure removes a class of
errors the network would otherwise have to learn from finite data.

### C3. Addressable memory is the capacity axis that scales

Per-layer n-gram embeddings raise a 1B model's 11-task average by 5.4 points over its
dense base (2612.13575); product-key memory has its own scaling laws over 421
endpoints and 44 configurations (2611.37471); a native hashed n-gram table accepts
forward-only writes with a 4.1M-parameter writer and keeps 16/16 facts after a
second write where gradient writes keep 2-4/16 (2610.31125); recitation as the
address of a forward-written n-gram memory closes the read loop (2612.24932).
Sparse lookup is a *different axis* from MoE: it costs no FLOPs per lookup and is
discrete, hence int8-exact.

### C4. Self-generated data works only when a verifier or curriculum keeps it at the frontier

Zero-data self-play pretraining (2609.30063), diagnosis-guided self-evolution that
finds the solver's weak topics instead of only escalating difficulty (2609.00768),
recursive self-play that preserves the task's principles (2612.14114), and
sample-efficiency accounting that treats verified tokens as the scarce resource
(2612.10086) all report gains - each with a filtering mechanism. Test-time on-policy
self-distillation can instead *collapse* thinking when the student's own errors
become the teacher signal (2612.17319). The verifier is what separates the two
outcomes.

### C5. For a byte-level student, the distillation interface dominates the loss

Byte-clock distillation at subword endpoints beats byte SFT (sibling
`small-models-heads/10`); offline cross-tokenizer distillation on a UTF-8 byte clock
avoids teacher VRAM entirely (2611.39489); a byte-level interface plus a lightweight
byte decoder head is a competitive cross-tokenizer baseline (2604.07466); and a
two-stage progressive-KD curriculum converts token-trained models to byte models
with 125B bytes (2602.01007). Rebar is already byte-level, so the alignment problem
disappears - what remains is *what* the teacher can see that the student cannot.

### C6. Context is a distillable resource whose value saturates

Repeating a teacher prompt improves predictions (2612.10980), and loops can be
distilled into feed-forward layers (2612.26865). But Rebar's measured window curve is
flat past 128 bytes [M, super-transformers], so a long-context teacher has almost
nothing to teach a short-window student on ordinary text. The falsifiable version:
context distillation should be a null on general bytes and a gain only on tasks whose
answer is a long-range function of the input.

### C7. Attention stores, recurrence computes - and an uncapped shortcut starves the state

Hybrid-model interventions separate exact retrieval (softmax KV) from global
properties carried by recurrent state (2612.28608). Attention Spoils Recurrence
proves the recurrent gradient vanishes when attention can copy, and recovers
W=256 recall from 10.4% to 99.0% by stochastically capping attention during training
(2612.21548, sibling `small-model-training/03`). At Rebar's 128-byte window the
shortcut is already narrow, but the same logic applies to the organ: if the organ is
always mounted in training, the network never learns to work without it.

### C8. Loops buy depth only with an external workspace

A single-block Universal Transformer fails Sudoku-Extreme without learned memory
tokens; 8-32 tokens give 57.4% exact match and 64 dilutes (2604.21999). A causal
latent workspace beats anchored-loop controls in five of six byte-level settings,
including at 0.918M parameters (2610.22796). Elastic-depth serving makes one looped
checkpoint serve several compute budgets (2611.03998), and a shallow pass can draft
for the full-depth target (2612.11533). Loops alone refine; loops plus state compute.

### C9. Byte-level hierarchy is a compute trade, not a capacity win

Hierarchical byte models underperform flat byte models on character-level
understanding (2609.00463); patch lag explains why (2605.09630); flat byte
transformers with hash embeddings overtake subword models as size grows and prefer
more data per parameter (2610.05978). At 3M with a 128-byte window, compute is
bounded, so hierarchy is not the lever.

### C10. Multi-token prediction is a training signal before it is a speed trick

MBP amortizes weight traffic with a single shared head and a boundary-aware mask
(2608.15454), while causal self-recursion argues that auxiliary MTP heads mostly
train themselves unless each horizon feeds the next (2610.24766). The capacity
question is whether forcing the model to commit to several bytes improves the
representation it uses for the first byte; the speed question is separate.

## New conclusions derived for Rebar

1. **The organ is a free label source, not only a runtime tool** (from C2, C3, C7).
   Rebar ships deterministic structure (grammar, schema, index) that knows exact
   intermediate state. Training the network to predict that state is supervised
   learning with unlimited exact labels and no inference cost - a capacity lever no
   prior Rebar finding has used. The counter-evidence is that trivial state is
   learnable without shaping representations (my aux-depth prototype: see
   `methods/01-organ-state-supervision.md`), so the state must be *hard* (values,
   not depth).
2. **The right way to spend capacity at 3M is to convert weights into lookup**
   (from C3 and the local pool redundancy). The 790.5k-parameter pool plus the 98.6k
   slow path are 29% of the model and nearly redundant on ordinary text; per-layer
   n-gram tables are a discrete, int8-exact, forward-updatable replacement.
3. **Self-improvement at 3M must be expert iteration with an exact verifier, not RL**
   (from C4 and the RLVR fragility). The verifier is already in the product (grammar
   and schema), and the prototype tests whether a 1M model can generate anything
   worth keeping.
4. **Context distillation is predicted null on general bytes and is only worth
   running where the task is long-range** (from C6 + local window saturation). This
   is a cheap negative that protects the budget.
5. **Serializing the computation into the organ's language beats deepening the
   network** (from C2, C7, C8). A trace that the organ can check is capacity that
   does not live in weights, and it converts a hard one-shot answer into local steps
   - the same mechanism as circuit reduction with a depth encoding (2608.31067).

## Where the papers disagree

| Question | Pro | Con | Resolution |
|---|---|---|---|
| Self-generated data at small scale? | 2609.30063, 2609.00768, 2612.14114 | 2612.17319 (thinking collapse), sibling RLVR fragility | verifier quality and frontier targeting decide; test with an exact verifier |
| Memory tables vs dense params? | 2612.13575, 2611.37471, 2610.31125 | local pool redundancy suggests routing is the problem | memory is a different axis; routing must be low-dimensional |
| Loops? | 2610.22796, 2611.03998 | 2604.21999 (memory necessary), sibling "loops refine" | loop with workspace/memory, else no |
| Hierarchical bytes? | 2603.03583, 2605.09630 (efficiency) | 2609.00463 (quality), 2610.05978 (flat wins) | compute-bound vs capacity-bound; at 3M capacity binds |
| Distillation? | 2602.01007, 2604.07466, 2611.39489 | sibling KD seed spread 2.8-48.7pp | interface first, seeds always |

## Residual

- No paper in the corpus studies a 3M-parameter byte model directly; the closest
  controlled tiny-scale evidence is 60K-0.9M (2609.29397, 2610.22796).
- The harvest is arXiv-only and English-only; non-arXiv lab reports were not scanned.
- Many of the 2,185 records are off-topic (the queries are broad by design); the
  200-item scan is ranked by theme score, not by citation quality.
