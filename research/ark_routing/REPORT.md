# Ark (Attention Routing Kernels) for Rebar: exploration report

Paper: Bick et al., *Not Every Token Deserves Softmax*, arXiv:2612.06276v1
(3 Dec 2026). Code: <https://github.com/goombalab/ark>, MIT (Copyright
2023-2025 Songlin Yang, built on Flash Linear Attention).

Worktree: `/data/agent-work/wt-ark2`, branch `research/ark-routing-2`, based on
`0584e8f` (latest rebar at the time of the run). Everything in this directory is
research code; nothing is wired into the shipped decoder.

## 1. Paper summary

**Idea.** Softmax attention uses an exponential kernel and must cache every
token; linear attention uses a factorizable kernel and compresses the past into
a fixed recurrent state. Ark chooses the kernel *per entry* - one token in one
KV group of one layer - with a learned linear router:

- retained entry (`r=1`): kept in the KV cache, read through the exponential kernel;
- non-retained entry (`r=0`): folded into the recurrent state `S = f S + phi(k) v^T`,
  `z = f z + phi(k)`, read through the linear kernel.

Every query reads both memories. The two branch outputs are merged in
normalizer space, `w = softmax(log Z_lin, log Z_exp)`, and both branches share
one data-dependent scalar decay per KV group. No RoPE: decay provides position.

**Router training.** The router sees only the token's own representation, before
any future query. It is trained *only* by an auxiliary loss on a few sampled
queries per sequence:

- KL between the full decayed softmax distribution (teacher) and the relaxed
  mixture `P~ = (r~ P_exp + (1-r~) P_lin)` renormalised, with `r~ = sigmoid(W_R x)`;
- a one-sided budget penalty `max(c*_lin - mean(1-r), 0)^2`, `c*_lin = 0.9`,
  with an adaptive multiplier updated by an EMA of the shortfall and a
  straight-through estimator.

The LM loss never trains the router and the auxiliary loss never trains the
backbone. The released config (`configs/ark_400M_lora64.json`) uses
`router_threshold=0.5`, `target_budget=0.9`, `alignment_weight=0.01`,
`budget_lambda_lr=0.01`, `budget_lambda_max=1000`, `num_aux_queries=10`,
`feature_map=1+elu`, per-branch QK-RMSNorm, linear-branch QK LoRA (rank 64).

**Claims and evidence (400M-2B, SlimPajama).** Competitive with Transformers and
GLA/GDN hybrids while storing ~90% less memory than a Transformer and 25-53%
less than hybrids; at 64K decode, 1.8x faster than a GLA hybrid and 3.8x faster
than FlashAttention-4. Retrieval needs the exponential branch: forcing all
entries to the recurrent state drops FDA from 71.9 to 0.0, while commonsense
tasks keep 94-101%. Learned routing beats content-agnostic allocation at equal
budget. Ablations: 1+elu > relu > exp; QK-RMSNorm and linear-only LoRA before the
norm are the best choices; convolution hurts; one sampled query already
prevents collapse.

**Stated limits.** Routing is committed at write time and cannot be revised;
the retention budget is a fixed target shared by all inputs, so the KV cache
still grows linearly at ~10% of the full rate; the scalar decay is weaker than
GDN's delta rule on hard multi-key tasks.

**Citations.** Bick et al. 2026 (Ark); Katharopoulos et al. 2020 (linear
attention); Yang et al. 2023/2024a (GLA/GDN); Dao and Gu 2024 (Mamba-2); Lin et
al. 2025 (Forgetting Attention); Arora et al. 2023b/2024 (SWDE/FDA/Based);
Hsieh et al. 2024 (RULER); Soboleva et al. 2023 (SlimPajama); Ai et al. 2024b
(BABILong); Zhang et al. 2024/2025 (Hedgehog/LoLCATS); Bick et al. 2025c
(gather-and-aggregate); Afzal et al. 2026 (Raven); Lufkin et al. 2026 (HAM).

## 2. What was built

- `ark_proto.py` - independent PyTorch reference of the Ark mixer, block and LM.
  Both branches are exact but naive (`O(T^2)`); no Triton, no Hopper.
- `test_ark_proto.py` - 8 unit tests: all-retained == softmax, none-retained ==
  linear, causality, determinism, router gradients only from the auxiliary loss,
  backbone detached from it, budget floor without collapse, memory accounting.
- `run_experiments.py` - matched-parameter training/eval driver over
  `softmax | linear | hybrid | ark | ark_random | ark_periodic`, with byte-LM,
  repair, MQAR, binding, copy and needle tasks. Every variant is matched on total
  parameters by searching the gated-MLP width; all variants see identical data
  order, steps and seeds.
- `probe_representation.py` - linear read-out of hidden states on fact-recall and
  induction episodes (no task oracle or scorer).
- `rebar_probe.py` - probes the shipped Rebar arms: attention concentration,
  oracle/random/periodic routing fidelity, linear-router learnability, memory
  crossover at Rebar geometry.
- `analyze_results.py` - aggregates the JSON outputs into the tables below.

## 3. Fit to Rebar

Rebar in this checkout: 3.08M-parameter byte-level model, width 128, 8 layers,
4 heads of 32 (MHA, so 4 KV groups), 128-byte trained window (2k long-document
arm), sinks plus carried keys (~200 keys at the default window, ~2.3k at 2k),
a 4-level delta-rule memory with GDN-2 gates, a shared 4-expert pool, a tile
bank / persistent index, and a CPU f32 Rust decoder with a prefix cache.

**Geometry and memory.** Ark's recurrent state per layer is
`kv_heads * (hd^2 + hd) = 4 * 1056 = 4224` scalars (135 KB f32 over 8 layers).
That equals the KV of ~18 keys at 10% retention, so Ark is memory-cheaper than
full attention beyond ~18 keys. But Rebar's KV is already O(window), not
O(context): at the default window it carries ~200 keys (410k scalars, 1.6 MB),
so Ark could shrink that fixed cost ~5.5x - it does not change the 32k-document
asymptotics, because the document history lives in the tile bank and prefix
cache, not in the KV cache. At the 2k window Ark is ~9x smaller than the carried
KV, which is the only regime where the trade is interesting.

**Compute.** Per byte per layer, window attention over ~200 keys costs ~51k
multiply-adds; Ark's state update plus read-out adds ~18k (~35% more mixer
compute) at the default window, but only ~3% at the 2k window. On a CPU-first
decoder that is a real cost for the shipped arm.

**Router overhead.** At Rebar's d=128 and 4 KV groups the router is 4x129
params per layer (~4.1k total, 0.13%). Linear-branch QK LoRA is the expensive
choice: rank 4 costs ~17k (0.5%), rank 64 (the paper's 400M setting) costs
~264k (8.6% of the whole model) - a large tax at 3M parameters.

**Tiny-scale behaviour.** The paper's smallest model is 400M, ~130x Rebar.
Measured here at ~1M and 3M parameters (below), Ark does not beat a matched
Transformer or hybrid on byte-level LM or repair; the extra routing machinery
costs capacity at this scale. The synthetic recall tasks saturate at this size,
so they do not separate the variants.

**f16.** The recurrent branch is numerically fragile in half precision: with
the whole model in f16 the linear-branch scores overflow and the logits become
NaN in most runs; bf16 keeps the range but changes logits by O(1-9) with 83-99%
top-1 agreement. The paper itself stores the recurrent state in fp32 by default
and only offers bf16 as an option. A Rebar adoption must keep `S`, `z` and the
merge in fp32; the CPU decoder is f32 anyway, so this constrains the GPU
training path, not serving.

**Cache, isolation, determinism.** Routing is deterministic at inference (a
threshold on the router score), so argmax decoding stays deterministic and
tenant isolation is unchanged. But the recurrent state is mutable per request
and must be (a) reset per request, (b) part of the prefix-cache snapshot - the
prefix cache keys on token prefix + tenant and restores a snapshot, and the
state is a deterministic function of the prefix, so the key stays valid but
`SpecSnapshot` gains ~34k f32 values (135 KB, ~6% of a 2 MB KV snapshot) and
`SNAPSHOT_VERSION` must change. Retained entries can be older than the carry
window, so the decoder's fixed ring buffer is no longer a sufficient store:
the retained list must be compacted and carried explicitly. That is the
largest engine change.

**Training and data.** The router's only signal is the softmax teacher over
the causal context. Rebar's attention is windowed, so the teacher is only
defined inside the window (~200 or ~2.3k keys); Ark's long-document benefit
can not be supervised beyond it without a different teacher. Rebar's data is
byte-level and tiny, and the router needs enough retrieval events to learn
from; the intent arm is trained on short requests, where Ark's memory saving
is negligible.

## 4. Results

All runs: one RTX 3070 (8 GB), CUDA torch 2.15.0+cu132 from
`~/.venvs/rebar-gpu`; parameter-matched variants (gated-MLP width searched per
variant); identical data order, steps and seeds within a matrix. Retention is
realised KV retention (target 10%) at evaluation time.

### 4.1 Controlled synthetic tasks (d64, 4L, 4H, 2 KV, hd16, T=128)

`results_synth.json`, 500 steps, 2 seeds, ~175k matched params:

| task | softmax | linear | hybrid | ark | ark_random | ark_periodic |
|---|---|---|---|---|---|---|
| mqar (16 pairs) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| binding | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| copy | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| needle | 0.359±0.238 | 0.102±0.016 | 0.105±0.012 | 0.117 | 0.117 | 0.492±0.395 |

Hard MQAR (32 pairs, T=256, 800 steps, `results_mqar_hard.json`): softmax,
hybrid, ark and ark_random are all 1.000 accuracy.

Ark at T=128 stores 3-5x fewer KV+state scalars than softmax (e.g. 9.3k vs
32.8k on MQAR) at realised retention 14-31%. Per-layer retention entropy
0.96-0.99: the router does not specialise layers at this scale. The recall
tasks saturate and the needle task is too noisy at 500 steps to separate the
variants; these results show parity, not an Ark advantage.

### 4.2 Byte-level LM and repair at Rebar width (d128, 8L, 4H, 2 KV, hd32, T=256)

`results_bytelm.json`, 400 steps, 2 seeds, 1,004,688 matched params:

| task | variant | val ppl | byte acc | KV+state scalars | retention |
|---|---|---|---|---|---|
| lm | softmax | 3.97 | 0.636 | 262,144 | - |
| lm | hybrid | 4.02 | 0.634 | 139,520 | - |
| lm | ark | 4.48 | 0.607 | 71,456 | 0.208 |
| repair | softmax | 6.73 | 0.505 | 262,144 | - |
| repair | hybrid | 6.80 | 0.501 | 139,520 | - |
| repair | ark | 7.35 | 0.481 | 71,840 | 0.210 |

Ark saves 3.7x memory and loses 0.5-0.6 perplexity on both tasks. At T=256 the
fixed recurrent state dominates the saving (73% less than the Transformer, not
the paper's 90%): the paper's 90% is at 8K, where the state is negligible and
only the 10% retained KV remains. Realised retention is 21%, not the 10%
target, because the budget multiplier has not converged in 400 steps. f16: NaN
fraction 1.0 on every task; bf16: max |Δ logit| 4.9 (lm) / 2.2 (repair), top-1
agreement 0.93 / 0.92.

### 4.3 Byte-level LM and repair at Rebar's parameter count (3.08M, T=128)

`results_bytelm3m.json` + `results_bytelm3m_repair.json`, 250 steps, 1 seed,
matched at 3,081,360 params:

| task | softmax | hybrid | ark | ark retention | ark KV+state |
|---|---|---|---|---|---|
| lm ppl | 4.69 | 4.75 | 5.39 | 0.29 | 54,720 |
| lm acc | 0.593 | 0.589 | 0.551 | | |
| repair ppl | 8.01 | 8.11 | 9.10 | 0.22 | - |
| repair acc | 0.458 | 0.457 | 0.429 | | |

The gap widens slightly with scale: Ark is 0.7 ppl behind softmax at 3M and
1.1 behind on repair, while storing 2.4x less. One seed; treat as directional.

### 4.4 Representation probe

`probe_repr.json` (d64, 4L, byte LM, 150 steps, matched 202k params; linear
read-out of hidden states, no task oracle or scorer):

| variant | induction acc | fact recall 8-way | fact recall 256-way |
|---|---|---|---|
| chance | 0.0039 | 0.125 | 0.0039 |
| softmax | 0.999 | 0.141 | 0.020 |
| hybrid | 1.000 | 0.148 | 0.008 |
| ark | 1.000 | 0.129 | 0.023 |

Induction/copy is linearly present in all three; arbitrary key-value facts are
not (8-way is at chance, 256-way is a few times chance). No variant separates.

### 4.5 Boarded Rebar probes

`probe_rebar128.json` - shipped 3.08M intent arm, 128-byte window, 24 sequences
(corpus + intent battery), 4 heads x 32, 4 sinks, 132 keys in the last tile:

| retention | oracle attention mass kept | output cosine | router AUC | precision@10% |
|---|---|---|---|---|
| 10% | 0.14-0.24 | 0.26-0.61 | 0.889 | 0.558 (base 0.102) |
| 50% | 0.56-0.69 | 0.82-0.92 | | |

Top-10% keys carry 25-32% of the mass; effective keys 9-39 of 132.

`probe_rebar2k.json` - 2k-window arm, T=512, 16 sequences, 516 keys:

| retention | oracle attention mass kept | output cosine | router AUC | precision@10% |
|---|---|---|---|---|
| 10% | 0.13-0.22 | 0.62-0.78 | 0.786 | 0.419 (base 0.100) |
| 50% | 0.55-0.67 | 0.83-0.94 | | |

Longer context does not make Rebar's attention sparse enough for 10%: an
oracle per-key router still loses ~80% of the mass. 50% retention is the knee.
The router is learnable (AUC 0.79-0.89), so the failure is the sparsity
assumption, not the router. Routing the held-out sequences with the learned
linear router (`probe_rebar128_learned.json`, 32 KV groups) keeps 0.17 of the
attention mass and cosine 0.28 at a 10% budget - about the oracle's mass and
only slightly below its cosine - so the router already does as well as a
per-key router can under this budget.

Memory at Rebar geometry: the recurrent state is 4,224 scalars per layer
(33,792 total, 135 KB f32), equal to the KV of 18 keys at 10% retention. At
32K a full-KV model would hold 67.1M scalars; Ark would hold 6.74M (9.9x). But
Rebar's KV is window-bounded: ~200 carried keys at the default window
(410k scalars, 1.6 MB) and ~2.3k at the 2k window (4.7M scalars, 18.9 MB).
Against that fixed cost Ark is 5.5x / 9.3x smaller, but Rebar's memory does
not grow with context in the first place - the 32K document budget is served
by the tile bank and prefix cache, not the KV cache.

## 5. Recommendation

**Reject for the shipped 128-byte Rebar arm. Plan a narrow pilot for the
2k-window long-document arm only if carried-window memory becomes a bottleneck.**

Why reject now:

1. **No asymptotic benefit.** Rebar's KV is already O(window). Ark shrinks a
   fixed, bounded cost (5.5x at the default window, 9.3x at 2k), not the 32K
   document memory, which lives in the tile bank and prefix cache.
2. **Measured quality cost at Rebar scale.** At 1.0M matched params Ark loses
   0.5-0.6 ppl on byte LM and repair; at 3.08M it loses 0.7 ppl on LM and 1.1 on
   repair (1 seed). The paper's competitiveness starts at 400M.
3. **10% retention is wrong for Rebar.** An oracle per-key router at 10%
   keeps only 14-24% of attention mass (cosine 0.26-0.61) on the shipped arm
   and 13-22% (cosine 0.62-0.78) on the 2k arm. 50% retention is the knee.
4. **Precision and compute.** f16 NaNs; bf16 costs O(1-5) logit error. The
   recurrent update adds ~35% mixer compute at the 128-byte window.
5. **Engine cost.** State in the prefix-cache snapshot (version bump), a
   compacted retained list instead of the fixed ring, reset/isolation rules,
   and a full Rust rewrite (the released Triton kernels need Hopper).

What would make it worth adapting: routing between the *existing* delta-rule
memory and a retained KV list in the 2k-window arm, at ~50% retention, where
the state cost is ~3% of attention and the memory saving is ~2x. The router is
learnable at Rebar's scale (AUC 0.89), so the blocker is the cost/benefit, not
the mechanism.

## 6. Plan, effort, risks

**Pilot plan (only if the 2k arm's memory is a real bottleneck):**

1. Prototype a 2k-window Rebar-shaped byte model (d128, 8L, 4H) with Ark
   routing between the existing GDN-2/delta memory and a retained KV list;
   match params/steps/data against the plain 2k baseline.
2. Train teacher-forced within the 2k window, retention 50%, state f32; track
   repair loss, retrieval probes and retention per layer.
3. Port the retention bookkeeping into the Python `Stepper` and extend
   `SpecSnapshot` (state + compacted retained entries) with a version bump and
   round-trip tests.
4. Only after a quality win: decoder-rs kernels (packed attention, log-space
   recurrence), prefix-cache tests, determinism and tenant-isolation tests.

**Effort estimate:** research prototype 1 day (done here); Python opt-in
integration 3-5 days; decoder-rs/organ integration 2-3 weeks; a proper 2k
training run 3-5 GPU-days.

**Risks:** quality loss at 3M (measured); router collapse or a fixed budget
that cannot adapt per input (paper's own limit); f16 overflow (measured);
prefix-cache/snapshot correctness; CPU recurrence cost at short windows;
teacher limited to the window; LoRA parameter tax at width 128 (rank 64 would
be 8.6% of the model); no upstream Triton kernel reuse on this hardware.

## 7. Commands, exit codes, files

Commands (all from `/data/agent-work/wt-ark2` unless noted; `PY` is
`/home/eclipse/.venvs/rebar-gpu/bin/python`; `TMPDIR=/data/agent-work/tmp`):

| command | exit | note |
|---|---|---|
| `$PY -m pytest research/ark_routing/test_ark_proto.py -q` | 0 | 8 passed |
| `$PY research/ark_routing/run_experiments.py --all ... --out results_synth.json` | 0 | 48 rows |
| `... --tasks lm,repair ... --out results_bytelm.json` | 0 | 12 rows |
| `... --tasks mqar ... --seq 256 --pairs 32 ... --out results_mqar_hard.json` | 0 | 1 row OOM-failed, rest 1.000 |
| `... --target-params 3080000 ... --out results_bytelm3m.json` | 0 | 2 rows OOM-failed under 5-way contention |
| `... --tasks repair --variants hybrid,ark ... --jobs 1 --out results_bytelm3m_repair.json` | 0 | rerun of the OOM rows |
| `$PY research/ark_routing/rebar_probe.py --ckpt .../rebar-intent-v3d.pt --n-seq 12 --out probe_rebar128.json` | 0 | |
| `$PY research/ark_routing/rebar_probe.py --ckpt /data/ornith-byte/reason_arm8w2048.pt --length 512 --n-seq 8 --out probe_rebar2k.json` | 0 | |
| `$PY research/ark_routing/f16_check.py` | 0 | writes `f16_check.json` |
| `$PY research/ark_routing/probe_representation.py --all --steps 300 ...` | killed | RAM pressure; softmax result kept |
| `$PY research/ark_routing/probe_representation.py --all --steps 150 ...` | see `probe_repr.json` | rerun |

Files (all under `research/ark_routing/`):

- `ark_proto.py`, `test_ark_proto.py` - reference mixer and its tests
- `run_experiments.py`, `analyze_results.py` - matched-parameter matrices and aggregation
- `probe_representation.py` - hidden-state probes
- `rebar_probe.py` - shipped-arm routing probe
- `f16_check.py` - half-precision comparison
- `results_synth.json`, `results_bytelm.json`, `results_bytelm3m.json`,
  `results_bytelm3m_repair.json`, `results_mqar_hard.json`,
  `probe_rebar128.json`, `probe_rebar2k.json`, `f16_check.json`, `probe_repr.json`
- `README.md`, `REPORT.md`

## 8. Residual

- The oracle in the Rebar probe is per-key aggregate-mass, not per-query
  optimal: it is an upper bound for any per-key router, so "10% is not enough"
  is robust, but the exact 50% knee could move.
- The 2k-arm probe used 512 bytes, not the 32K document budget.
- The 3M byte-LM runs are one seed and 250 steps; treat the size of the gap as
  directional, not the ranking.
- Only the shipped intent arm and one 2k arm were probed, on short texts.
- The representation probe is partial (softmax only at 300 steps) and is a
  linear read-out, not a task score. Per instruction no LME oracle, scorer or
  lookup was used.
- No production integration was attempted; no Hopper kernels were available.
  The prototype is naive PyTorch, so its latency is not a performance claim.
- The Totem memory store timed out on every call this session, so nothing was
  reused from or written to project memory.
