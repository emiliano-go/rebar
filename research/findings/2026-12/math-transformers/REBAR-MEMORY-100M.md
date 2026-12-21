# Rebar-Memory-100M: allocation of per-layer n-gram memory under a 100M active-parameter budget

Date: 2026-12-21. Worktree: `/data/agent-work/wt-math-cheap`
(`/home/eclipse/Documents/GitHub/rebar` only read, never edited).
CPU-only, 8 torch threads, shared with other agents (load average 44-52 on 16
cores during the sweep), so wall times are not clean.

Question: for a sub-100M-active-parameter byte LM with host/SSD n-gram tables
read through per-layer gates, what is the optimal allocation of

1. active parameters between the backbone and the memory read path,
2. host table entries between layers and between n-gram orders,
3. host table entries between a *prior* memory (counts / learned embeddings)
   and a *pointer-copy* memory (exact n-gram to span, which raises exact match
   at unchanged BPB),

and what configuration of "Rebar-Memory-100M" follows, with its active
parameters, table bytes, FLOPs and bpc?

Status labels: **measured** = ran here or given by the parent as a real-arm
result; **modeled** = follows from a stated law, not measured at 100M;
**open** = not settled.

## Recommendation (one box)

**Rebar-Memory-100M**: 12 layers, `d = 768`, 12 heads, GQA with 2 KV heads,
**2 attention layers (NoPE) + 10 Mamba-2**, dense SwiGLU `ffn = 2048`, n-gram
read at every layer (4 orders, width 8, diagonal hidden gate).

- active parameters: **96,424,680** (backbone 96.12M + read path 0.30M)
- host tables: **8 GiB** shared embedding rows (859M rows, int8+fp16) +
  **4 GiB** pointer-copy rows (286M rows at 15 B)
- bytes read per token: **400 B** embedding + pointer lines; KV **2 KiB/token**
  plus **3.93 MB** Mamba state per sequence
- FLOPs/token: **0.193 GFLOPs** inference at 2k context, 0.58 GFLOPs training
- bpc: 0.470 measured at the 3.08M arm with 3 MiB of tables; **0.19-0.29
  modeled at 100M on intent-like data, open on general text**
- EM: **+12.6 points** measured on the real arm with pointer-copy memory
  (59.2% -> 71.8%, n=500)

Everything after the first three lines is modeled or measured elsewhere; the
sections below separate the three.

## 1. Exact accounting

`design_100m.py` builds the real `Rebar7` class (dense, no MoE) and counts its
parameters, then adds the memory read path: per layer `O r d` projection
parameters and `d` diagonal-gate parameters (orders `O = (2,3,4,5)`, embedding
width `r = 8`). Table rows are `r` int8 code bytes plus one fp16 scale
(`row_bytes = 10`).

| config | backbone | memory proj | memory gate | active | bytes/token | GFLOPs/token |
|---|---|---|---|---|---|---|
| d=768, L=10, heads=12, 8 GiB host | 97,599,493 | 245,760 | 7,680 | **97,852,933** | 400 | 0.196 |
| d=704, L=12, heads=11, 8 GiB host | 97,906,117 | 270,336 | 8,448 | **98,184,901** | 480 | 0.196 |
| d=640, L=14, heads=10, 8 GiB host | 94,056,837 | 286,720 | 8,960 | **94,352,517** | 560 | 0.189 |
| d=512, L=10, heads=8, 8 GiB host | 43,439,877 | 163,840 | 5,120 | **43,608,837** | 400 | 0.087 |

Every active count is under 100M with the tables entirely outside it: at 8 GiB
and 97.85M active the host table is **87.8 bytes per active parameter**, 8.8
table rows per active parameter (10 bytes each).

## 2. Bounds and invariants

Let `P` be active parameters, `L` layers, `O` orders, `r` embedding width, `T`
table rows, `w` row bytes, `M` host memory bytes, `BW` host bandwidth.

1. **Active budget.** `P_bb + L(O r d + g d) ≤ 100e6`. At the primary config
   the read path is 0.26% of `P`, so the budget is a backbone budget.
2. **Host capacity.** `T w ≤ M`. 8 GiB at 10 B/row is 858,993,459 rows.
3. **Bandwidth.** `L O (r + 2)` bytes per token = 400 B. At 500 tokens/s that
   is 200 kB/s, four orders below one SSD; bandwidth is never the binding
   constraint.
4. **Latency.** `L O = 40` independent lookups per token; with 16 outstanding
   misses that is 3 dependent rounds, about 0.24 us on DDR4, against the
   ~2 ms/token of a 0.2 GFLOPs model on CPU. Latency is hidden, not free.
5. **Compute.** `FLOPs/token = 2P + 2L O r d + 2L g d = 1.954e8` (inference),
   `5.86e8` (training). The 2-3x larger dense target costs 0.39-0.59 GFLOPs.
6. **Collision saturation.** A table with `B` buckets holding `n` distinct
   n-grams has a unique-bucket fraction `e^{-n/B}`; the marginal value of a
   bucket is proportional to `e^{-n/B}/n`. Allocate until `B ≈ n`; past that
   the return is exponentially small.
7. **Entropy floor.** No allocation can take bpc below the conditional byte
   entropy of the corpus; memory can only approach it faster.

## 3. Allocation law

Model: a layer reading order `o` with `B` stored rows for `n_o` distinct
n-grams reduces the remaining loss by the saturating factor

    g_o(B) = g_max,o (1 - e^{-B/n_o}).

This is the coverage curve measured directly on the intent corpus (section 5,
order 4: 72.3% at 1000 rows, 97.9% at 10k, 99.6% at 100k). Under a total table
budget `R` spread over `L` layers,

    G(L) = L (1 - e^{-R/(L n)}),

the marginal gain of one more layer is the positive quantity

    dG/dL ∝ 1 - e^{-u}(1 + u),   u = R/(L n) > 0,

and the total is bounded by `R/n` (the ideal one-row-per-ngram table). Both
inequalities are Lean-checked (`proofs/Alloc.lean`,
`marginal_layer_gain_pos`, `gain_le_budget_per_ngram`, exit 0).

Three consequences:

- **Many layers.** `dG/dL > 0` for every `L`: at a fixed table budget, add
  layers until the per-layer cost (gate parameters, bytes, latency) balances
  the marginal gain. Near saturation the gain per layer is `∝ R²/(2 L² n²)`,
  so the optimal layer count grows with the table budget and falls with `√n`.
- **Per-order.** Equalize marginal gains `(g_max,o/n_o) e^{-B_o/n_o} = λ`:
  `B_o = n_o (ln(g_max,o/n_o) - ln λ)`. Small-n orders saturate first; the
  water-filling rule is `B_o = min(n_o, ...)` then split the remainder in
  proportion to `n_o`. With 859M rows and a 10B-byte corpus: order 2 gets its
  full 65,536, order 3 its 16,777,216, and orders 4/5 split the remaining
  842M rows.
- **Prior vs pointer.** A pointer-copy row (exact n-gram to span) costs no
  active parameters and does not change the next-byte distribution once the
  copy is exact: it moves exact match, not BPB. It is therefore a separate
  sparsity axis with its own budget. Scalarizing `J = BPB + γ·EM`, the
  optimum equalizes `∂J/∂byte` across the embedding table and the pointer
  table; because the pointer axis has zero active-param cost, it is funded
  from host memory first up to its coverage saturation, then the embedding
  tables take the rest.

## 4. Measured sweep: allocation at the 3.08M arm

Frozen shipped arm (`models/rebar-intent-v3d.pt`), only the tables, projection
and gates trained, 300 Adam steps, batch 4, sequence 256, 32 fixed 256-byte
windows of `val.jsonl`, held-out BPB. All memory arms carry the same
786,432 table floats (3.0 MiB). Full protocol in `PRE-REGISTRATION.md` and
`PRE-REGISTRATION-2.md`. L8-chan seeds 1-2 and L8-chan-2x seeds 0-1 were
recovered from the run output (`results/round1_recovered.log`): the process was
stopped before the final JSON dump, so `results/alloc_gating.json` holds only
the arms written before that point.

| arm | layers | gate | seeds | BPB mean | range | vs dense |
|---|---|---|---|---|---|---|
| none | 0 | - | 3 | 0.7110 | - | 0 |
| L1-scalar | 1 | scalar | 3 | 0.5989 | 0.5929-0.6034 | -15.8% |
| L1-chan | 1 | channel | 3 | 0.6656 | 0.6652-0.6659 | -6.4% |
| L4-chan | 4 | channel | 3 | 0.5179 | 0.5165-0.5187 | -27.2% |
| L8-scalar | 8 | scalar | 3 | 0.4701 | 0.4688-0.4715 | -33.9% |
| L8-chan | 8 | channel | 3 | 0.5047 | 0.5032-0.5071 | -29.0% |
| L8-chan-2x | 8 | channel | 2 | 0.5042 | 0.5033-0.5050 | -29.1% |
| L8-shared-chan | 8, one shared table | channel | 2 | 0.5207 | 0.5199-0.5214 | -26.8% |
| L8-chan-orderprop | 8 | channel | 2 | 0.5050 | 0.5045-0.5056 | -29.0% |

Verdicts against the pre-registered rules:

- **H1 (many layers): passes.** L8-chan 0.5047 is 24.2% below L1-chan
  0.6656, far past the 2% threshold. The measured gain over the dense trunk
  grows as `L^0.37` at fixed table bytes (scalar arms: 0.112 at L=1, 0.241 at
  L=8), sublinear as the saturating model predicts but weaker than its
  independent-layer form.
- **H2 (rich gate): killed.** At 8 layers the channel gate is 7.4% *worse*
  than the scalar gate (0.5047 vs 0.4701), and at 1 layer it is 11.1% worse.
  The N-gram PLE channel-gate claim does not transfer at this scale.
  Caveat: the channel gate starts at `sigmoid(-4) = 0.018` where the scalar
  gate starts at `tanh(0) = 0`, so its gradient is 50x smaller at step 0;
  this is an initialization confound, not necessarily a capacity result.
- **H3 (success vs the trunk): passes.** The best arm cuts BPB by 33.9%,
  well past the 5% threshold.
- **H4 (2x memory efficiency): passes.** Doubling the table from 3.0 to
  6.0 MiB changes BPB from 0.5047 to 0.5042 (0.1%), so the 3.0 MiB allocation
  is as good as the 6.0 MiB one: table returns have flattened.
- **H5 (sharing): killed.** One shared table read by 8 layers (0.5207) is
  3.2% worse than 8 separate tables at the same total floats (0.5047), not
  within 0.5%. Chorus's 87%-smaller-table result does not transfer to a 3.08M
  arm with 3 MiB of tables.
- **H8 (per-order allocation): killed.** Proportional buckets (0.5050) are
  0.1% worse than equal buckets (0.5047): inside the seed spread and not the
  predicted direction.

## 5. Pointer-copy axis

Parent's real-arm measurement (given, held-out n=500): exact n-gram
pointer-copy memory raises EM 59.2% -> 71.8% (+12.6 points) at unchanged BPB,
while count-prior logits *hurt* (34% vs 59%). The first is a new sparsity axis,
the second is a rejected variant and is recorded as such.

The pointer table's coverage law is measured here on the intent corpus
(`train.jsonl` -> `val.jsonl`, 99,628 held-out positions):

| order | distinct val grams | top-1k | top-10k | top-100k |
|---|---|---|---|---|
| 2 | 1,018 | 0.9989 | 0.9999 | 0.9999 |
| 3 | 4,287 | 0.8647 | 0.9992 | 0.9992 |
| 4 | 8,716 | 0.7227 | 0.9785 | 0.9963 |

The pointer axis saturates at the support size, exactly like the embedding
axis; for order 4 ten thousand rows cover 97.9% of held-out positions. A
pointer row is ~15 bytes (8-byte key fingerprint, 4-byte position, 2-byte
length, 1 checksum), so 4 GiB holds 286M exact n-grams - saturated for the
small corpus, water-filled for a 10B-byte one.

The two axes have different objectives, so the allocation law is a scalarized
KKT condition. With `J = BPB + gamma * EM`, `EM = EM_dense + h(b_p)
(1 - EM_dense)` on a hit that copies exactly and `h(b_p) = 1 -
e^{-b_p/(15 n)}`,

    dBPB/db_e = gamma * dEM/db_p
    (g_max/n_o) e^{-B_o/n_o} * (1/row_bytes_e)
        = gamma * (1 - EM_dense) e^{-b_p/(15 n)} / (15 n).

The parent's measurement implies the useful hit rate directly: with
`EM_dense = 0.592` and `EM_mem = 0.718`, `h = (0.718-0.592)/(1-0.592) = 0.309`
if hits copy exactly. The pointer axis is then 30.9% of the way to its
saturation, where its marginal EM per byte is still large - the KKT condition
above says it should be funded before the embedding table when `gamma` is not
tiny. Bytes and latency are reported separately, never folded into the active
parameter count: 8 GiB embedding + 4 GiB pointer, 400 B/token of embedding
reads plus at least one 64 B cache line per pointer lookup.

## 6. Rebar-Memory-100M

Primary configuration (**measured geometry, modeled quality**):

- Backbone: `d = 768`, 10 layers, 12 heads, SwiGLU, dense: 97,599,493 params.
- Read path: 4 orders, width 8, diagonal hidden gate: 253,440 params.
- **Active: 97,852,933 parameters** (2.1M under budget).
- Host tables: 8 GiB int8+fp16 = 858,993,459 rows, shared across layers
  (Chorus-style), water-filled per order as in section 3.
- Pointer-copy table: a separate 4 GiB slab, 286M rows of 15 bytes.
- **400 bytes read per token**, **0.196 GFLOPs/token** inference,
  **0.586 GFLOPs/token** training.
- Ratio: 489,000 FLOPs per byte read, so the design is compute-bound, not
  bandwidth-bound: at 500 tokens/s it reads 200 kB/s and needs 98 GFLOPs/s;
  one SSD at 3 GB/s could feed 7.5M tokens/s.
- Target: match a 200-300M dense model at 2x-3x its FLOPs, i.e. 0.39-0.59
  GFLOPs/token. The 100M design runs at exactly half and one third of that
  compute while holding 87.8 host bytes per active parameter.

## 7. Hybrid backbone: Mamba-2, sparse attention, MoE, memory

Sources: Nemotron-Labs Cascade-3 model page and the Nemotron 3 Super blog
(links in section 8). Given layer facts used here: Cascade-3 30B-A3B has 52
layers = 6 GQA/NoPE + 23 Mamba-2 + 23 MoE, 3B active, 6 KiB KV per token,
MoE 6-of-128 plus a shared expert; Nano 4B has 4 GQA + 21 Mamba-2 + 17 FFN;
Super uses latent MoE to call 4x experts at the same inference cost.

Allocation at `d = 768`, 12 layers, 12 heads, GQA with 2 KV heads in the
attention layers, Mamba-2 with `d_inner = 2d = 1536`, `d_state = 64`,
conv kernel 4, `dt_rank = 48`:

| component | per layer | count | active |
|---|---|---|---|
| Mamba-2 mixer | 3,654,500 | 10 | 36,545,000 |
| GQA/NoPE attention | 1,376,384 | 2 | 2,752,768 |
| SwiGLU FFN, ffn=2048 | 4,718,592 | 12 | 56,623,104 |
| embedding + head (tied) | | | 199,680 |
| n-gram read path (4 orders, r=8, diagonal gate) | 25,344 | 12 | 304,128 |
| **total active** | | | **96,424,680** |

State and KV accounting (the reason for the hybrid):

- Mamba-2 recurrent state: `12 heads x 128 head_dim x 64 state x 4 B` =
  393,216 B per layer, **3.93 MB per sequence** for 10 layers, independent of
  context length.
- Attention KV: 2 layers x 2 (k,v) x 256 x 2 B = **2 KiB per token**.
  Twelve all-attention layers at the same width would be 12 KiB/token; the
  hybrid is 6x smaller, and at T = 8192 the KV (16 MiB) is 4x the Mamba state.
- Host tables: 8 GiB shared embedding rows + 4 GiB pointer rows.

FLOPs/token = `2 x 96.4M + 2 x n_attn x T x d` = 192.9 MFLOPs + `3072 T`:
6.3 MFLOPs at T=2048, 25.2 MFLOPs at T=8192 (+13%).

Predicted regimes (modeled):

| context | binding resource | allocation |
|---|---|---|
| T < 1k | active FLOPs | attention-only is fine; Mamba's constant state is not yet a win |
| 1k-8k | KV bytes | hybrid 10 Mamba + 2 attention; memory tables dominate capacity |
| > 8k | attention KV | hybrid mandatory; add memory, not more attention |

MoE at this scale: with 4 experts top-2, expert ffn 768 and a shared 768
expert, active FFN rises 4.72M -> 5.31M per MoE layer (+0.59M) and total MoE
parameters rise by 8.85M per layer. Two or three such layers cost +1.2-1.8M
active, i.e. 1-2 layers of width. Given that host memory adds capacity at zero
active FLOPs and the measured arm memory cut BPB by 33.9%, the allocation
should fund memory first; **MoE does not pay at 100M active unless its
marginal BPB per active FLOP exceeds the memory's marginal BPB per host byte**
(U-shaped optimum of 2601.07372 pushed to the memory side by cheap host
memory). This is a modeled verdict, tested only qualitatively by the small
sweep below.

Small sweep (`hybrid_sweep.py`, d=128, 6 layers, 4 heads, 150 steps, batch 8,
sequence 128, one seed, intent stream; "Mamba-2" here is its SSD recurrence in
plain PyTorch, CPU):

| arm | mix | active params | FLOPs/token | held-out BPB |
|---|---|---|---|---|
| attn | 6 attention | 855,552 | 1,907,712 | 3.1973 |
| mamba | 6 Mamba-2 | 861,720 | 1,723,440 | 1.4012 |
| hybrid15 | 1 attention + 5 Mamba | 860,692 | 1,754,152 | 1.4490 |
| hybrid25 | 2 attention + 4 Mamba | 859,664 | 1,784,864 | 1.4942 |
| attn+mem | 6 attention + memory | 1,454,598 | 3,105,804 | 1.8085 |
| hybrid15+mem | hybrid + memory | 1,459,738 | 2,952,244 | 1.4486 |

Compute-normalized (BPB per GFLOP/token): Mamba 0.813, hybrid15 0.826,
attention 1.676. The hybrid and Mamba arms pass the 5-10% kill rule by a wide
margin at this scale; going from 1/6 to 1/4 attention layers does not help
(1.449 -> 1.494). Memory helps attention (3.20 -> 1.81) but not the hybrid
(1.449 -> 1.449), which is consistent with the recurrent state already
carrying local n-gram information. Caveat: the memory arms carry 70% more
active parameters, so their numbers are confounded, and one seed at 150 steps
is exploratory, not decisive.

## 8. bpc and EM projections

- **Measured at the arm (3.08M active, intent val):** dense 0.711 BPB; with
  3 MiB of 8-layer n-gram memory 0.470 BPB (round 1, scalar gate).
- **Modeled for 100M:** applying a Chinchilla-style `L(P) = L∞ + A P^{-α}` with
  `α = 0.34` calibrated on the 3.08M point gives a dense 100M BPB of about
  0.29 on the same distribution; the measured 34% memory reduction would take
  it to about 0.19. Both figures are extrapolations, and the general-text
  numbers will be higher: report **bpc 0.19-0.29 modeled, open**.
- **Effective-parameter multiplier (modeled):** the measured memory gain of
  0.241 BPB is 0.167 nats; at `dL/dlnP = -0.208` nats per e-fold the same gain
  is worth a 2.2x parameter multiplier. This is the arithmetic behind the
  "2-3x larger dense" target, not a measurement.
- **EM:** the pointer axis is worth +12.6 points measured on the real arm at
  n=500; a 100M model with a saturated pointer table is modeled to keep that
  gain, open at scale.

## 9. Literature (fresh, last six months, plus citation follow)

`arxiv_recent.tsv` (39 papers, 2026-06-21..2026-12-21, six topic queries) and
`s2_follow.tsv` (112 references of 2612.13575 from the Semantic Scholar graph
API; three 429 retries then success). Most relevant:

- N-gram PLE, [2612.13575](https://arxiv.org/abs/2612.13575): many layers,
  channel gates, n-gram keys; +5.4 downstream vs +0.7 for Engram at 1B dense.
- Chorus, [2611.23386](https://arxiv.org/abs/2611.23386): one shared table,
  per-layer projection and hidden-state rescaling; matches per-layer tables
  with 87% smaller tables.
- FactorEngram, [2609.35578](https://arxiv.org/abs/2609.35578): basis-level
  gating, insertion before attention in middle layers.
- COUNT, [2610.20456](https://arxiv.org/abs/2610.20456): unlearned host n-gram
  counts give the validation loss of 57% more compute at 1B.
- Conditional Memory / Engram, [2601.07372](https://arxiv.org/abs/2601.07372):
  O(1) lookup, U-shaped MoE-vs-memory allocation, 27B, NIAH 84.2 -> 97.0.
- Low-bit n-gram tables: [2610.31646](https://arxiv.org/abs/2610.31646),
  [2610.21810](https://arxiv.org/abs/2610.21810); PLE compression:
  [2610.31309](https://arxiv.org/abs/2610.31309).
- From the citation follow: Infini-gram (unbounded n-gram LMs, 2024), Memory
  Layers at Scale (2024), N-Grammer (2022), Hash Embeddings (2017), the
  Zipf/smoothing line (Kneser-Ney, Chen-Goodman).
- Hybrid backbone: [Nemotron-Labs Cascade-3](https://research.nvidia.com/labs/nemotron/nemotron-cascade-3/)
  and [Nemotron 3 Super](https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/).

## 10. Measured / modeled / open

- **Measured:** active-parameter counts of the real Rebar7 class; the arm
  sweep results (section 4: many layers +, channel gate -, sharing -,
  per-order -); intent-corpus n-gram counts and pointer coverage (section 5);
  the small hybrid sweep (section 7: Mamba/hybrid beat attention at matched
  params and FLOPs, extra attention layers do not help, memory is redundant
  next to the recurrent state in one seed); the Lean lemmas (exit 0); the
  parent's real-arm EM result (+12.6 points, n=500).
- **Modeled:** the 100M bpc and the 2-3x effective-parameter multiplier; the
  optimal layer count at 100M; the water-filling split at 10B bytes; the MoE
  verdict; the hybrid regime map.
- **Open:** the 100M bpc on general text; whether the channel-gate advantage
  of N-gram PLE appears at larger width (it does not at 3.08M, and the gate
  init is a confound); the pointer axis at 100M; whether the arm-scale
  sharing and per-order negatives persist at 100M.

## 11. Reproduction

```
cd /data/agent-work/wt-math-cheap
python3 design_100m.py                     # exact parameter accounting
python3 engram_alloc.py --steps 300 --seeds 0,1,2 --eval-windows 32 \
    --arms none,L1-scalar,L1-chan,L4-chan,L8-scalar,L8-chan,L8-chan-2x
python3 engram_alloc2.py --steps 300 --seeds 0,1 --eval-windows 32 \
    --arms L8-shared-chan,L8-chan-orderprop
python3 hybrid_sweep.py --steps 150 --seq 128 --seeds 0 \
    --arms attn,mamba,hybrid15,hybrid25,attn+mem,hybrid15+mem
python3 ingest_recent.py                   # arXiv last-six-months + S2 follow
# Lean (uses the existing Mathlib cache read-only):
BASE=/data/agent-work/wt-math-transformers/research/proofs/math-transformers/.lake
LEAN_PATH=$(find $BASE -maxdepth 7 -type d -path '*/build/lib/lean' | tr '\n' ':') \
  lean -o proofs/Alloc.olean proofs/Alloc.lean
```
