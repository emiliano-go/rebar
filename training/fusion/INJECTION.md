# Context injection for a 3M byte arm: mechanisms, measurements, default decision

Status: research branch `research/inject-arxiv3`, every variant opt-in.
Worktree: `/data/agent-work/wt-inject-arxiv3`, based on `0584e8f`.
Hardware: one shared RTX 3070 8 GB (several agents on it), CPU-bound product
runs on the same host. Numbers were taken under that contention; the paired
comparisons are still valid because every arm sees the same episodes.

## 1. Question and constraints

The fusion adapter compresses an organ payload into 16 memory tokens and
injects it into a frozen 3,079,826-parameter byte arm. The measured problem is
not cost - it is that the summary is lossy and the binding is weak: the
16-token resampler collapses (`pair_cos` 0.95, effective rank 1.2 in the
delta-rule run), and every memory variant scored EM 0 on the held-out suites
while the prompt form scored non-zero.

Constraints kept:

- 3M byte arm, CPU-capable serving; per-session isolation; prefix cache stays
  usable where the mechanism claims it.
- no LongMemEval oracle, scorer or lookup edits: LME is measurement only.
- every variant sees the same episodes, optimizer budget and frozen base;
  prompt and `prompt_big` (LoRA r=32) are the matched controls.
- held-out splits are disjoint in entities, templates, MQAR alphabets and
  command-value hash buckets, so an answer cannot come from a training prior.
- a fixed eval episode stream (`--eval-seed 1234`) so two variants are scored
  on the same episodes; without it the stateful training rng gives each
  variant a different eval set and the comparison is noise.

## 2. Literature map

Verified against the arXiv API on 2026-12-19 (id, title, first submission).

| family | source | mechanism | what it fixes |
|---|---|---|---|
| prompt compression | [Gist 2304.08467](https://arxiv.org/abs/2304.08467) (2023-04-17) | compress a prompt into gist tokens | summary must carry the prompt |
| | [AutoCompressor 2305.14788](https://arxiv.org/abs/2305.14788) (2023-05-24) | summary vectors as soft prompts, unsupervised | summary trained for reuse |
| | [ICAE 2307.06945](https://arxiv.org/abs/2307.06945) (2023-07-13) | autoencoding + LM objective on memory slots | summary must reconstruct |
| | [Compressive Transformer 1911.05507](https://arxiv.org/abs/1911.05507) (2019-11-13) | learned compressor + reconstruction loss | compression loss, not mean pooling |
| | [Prefix-Tuning 2101.00190](https://arxiv.org/abs/2101.00190) (2021-01-01) | continuous prefix | soft prompt interface |
| | [RMT 2207.06881](https://arxiv.org/abs/2207.06881) (2022-07-14) | memory tokens across segments | fixed memory budget |
| association / fast weights | [FWP 2102.11174](https://arxiv.org/abs/2102.11174) (2021-02-22) | linear attention is outer-product memory; delta rule | key/value interference |
| | [DeltaNet 2406.06484](https://arxiv.org/abs/2406.06484) (2024-06-10) | parallel delta rule over sequence length | trainable associative memory |
| | [Memorizing Transformers 2203.08913](https://arxiv.org/abs/2203.08913) (2022-03-16) | kNN over past (key, value) | non-parametric memory |
| | [NTM 1410.5401](https://arxiv.org/abs/1410.5401) (2014-10-20) | differentiable external memory | copy/recall by addressing |
| cross-attention / retrieval adapters | [RETRO 2112.04426](https://arxiv.org/abs/2112.04426) (2021-12-08) | chunked cross-attention to retrieved neighbours | exact tokens at exact positions |
| | [Perceiver IO 2107.14795](https://arxiv.org/abs/2107.14795) (2021-07-30) | latent bottleneck by cross-attention | fixed latent budget |
| | [Unlimiformer 2305.01625](https://arxiv.org/abs/2305.01625) (2023-05-02) | kNN cross-attention per decoder layer | long input without truncation |
| | [Flamingo 2204.14198](https://arxiv.org/abs/2204.14198) (2022-04-29) | gated cross-attention, tanh gate | stable deep injection |
| weight space / hypernet | [HyperNetworks 1609.09106](https://arxiv.org/abs/1609.09106) (2016-09-27) | a net generates another net's weights | dynamic weights |
| | [FiLM 1709.07871](https://arxiv.org/abs/1709.07871) (2017-09-22) | feature-wise scale/shift | cheap conditioning |
| | [LoRA 2106.09685](https://arxiv.org/abs/2106.09685) (2021-06-17) | low-rank weight delta | parameter-matched adaptation |
| | [ROME 2202.05262](https://arxiv.org/abs/2202.05262) (2022-02-10), [MEMIT 2210.07229](https://arxiv.org/abs/2210.07229) (2022-10-13) | rank-one / mass editing of MLP weights | per-request knowledge write |
| representation / steering | [RepE 2310.01405](https://arxiv.org/abs/2310.01405) (2023-10-02), [Function Vectors 2310.15213](https://arxiv.org/abs/2310.15213) (2023-10-23) | population-level directions, task vectors | context as a direction |
| optimisation | [QK-Norm 2010.04245](https://arxiv.org/abs/2010.04245) (2020-10-08) | L2-normalise q/k before softmax | attention-logit saturation |
| copy / binding probe | [Repeat After Me 2402.01032](https://arxiv.org/abs/2402.01032) (2024-02-01) | copying separates transformers from fixed-state models | copy is the binding limit |

Reading of the map that drove the choice: a 16-token summary is a *fixed
state*, and the literature's answer to a fixed state that loses associations
is not a wider MLP - it is (a) train the compressor to reconstruct, (b) give
the memory an outer-product/associative form written by the delta rule, and
(c) let the decoder cross-attend to the exact states at depth. Those are the
three mechanisms below; distillation from the prompt teacher is the fourth.

## 3. Mechanisms implemented

1. `prefix_recon` - the 16-token summary is trained to reconstruct the payload
   it compressed (`ReconDecoder`: positional query, cross-attention into the
   memory tokens, frozen byte embedding as readout, cross-entropy over the
   payload bytes). Auxiliary only: the forward logits are unchanged
   (`adapter_test.py::test_recon`).
2. `wi_fastkv` - per-target associative memory written with the delta rule in
   closed form, `W = V^T (K K^T + lambda I)^-1 K` (the WY form DeltaNet uses to
   chunk the recurrence), over the memory tokens. Identity at init
   (`v_proj` zero), per-row, so a session's memory is its own.
3. `cross_deep_qk` - per-block cross-attention over the encoder's token states
   at rank 32 instead of full width on two blocks, cosine q/k (QK-norm) and a
   gate warm start 0.1 (Flamingo's tanh gate).
4. `cross_distill` - `cross_deep_qk` distilled from the prompt form of the
   same episode: KL on answer positions only, teacher run with the memory
   pathway cleared and the same LoRA capacity, starting at step 300.

Zero-init and warmup: every branch is identity at init and its last
projection is zero; gates start closed except `cross_deep_qk`/`cross_distill`
(warm 0.1); the reconstruction head costs nothing at inference; distillation
ramps on after the student has a working decoder.

Serving implications, kept for the default decision: prefix tokens are
cacheable in the existing per-tenant prefix cache; cross-attention memory is
per-session state beside the decoder and does not enter that cache; a
weight-space delta is a per-session copy of the targeted weights (6.0 MiB f32
for qkv/out/w1/w2 on eight layers) and must be part of any prefix-cache tag.

## 4. Protocol

- tasks: fact_recall, structured, span, mqar, command_value, copy; eval adds
  multihop and update (transfer).
- controls: prompt (LoRA r=4), prompt_big (LoRA r=32, parameter-matched).
- 800 steps, batch 1, AdamW lr 1e-3, curriculum facts 1..4, seed 0, fixed eval
  stream, eval-n 8, chunked eval, grad checkpointing for the memory arms.
- metrics: EM, answer CE, token accuracy, first-answer-byte accuracy (the
  binding decision), seconds/step, decode latency, peak RSS, GPU peak.
- product side: LongMemEval held-out split (85 cases) through the real tool
  server and organ archive, paired per case; default vs injection modes.

## 5. Results

### 5.1 Matched 800-step comparison (one seed, fixed eval episodes)

| variant | params | mean EM | mean CE | mean first | mqar CE | copy CE | cmd CE | sec/step | lat b1/b4 ms | RSS MB | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 65536 | 0.016 | 1.655 | 0.156 | 3.61 | 3.99 | 1.82 | 0.158 | 2.9/2.4 | 1872 | 242 |
| prompt_big | 524288 | 0.031 | 1.681 | 0.141 | 3.19 | 4.18 | 2.12 | 0.140 | 3.1/9.2 | 1872 | 252 |
| prefix_recon | 793984 | 0.000 | 1.617 | 0.125 | 3.70 | 3.66 | 1.65 | 0.164 | 6.3/4.5 | 1940 | 95 |
| cross_deep_qk | 695305 | 0.000 | 1.605 | 0.156 | 3.07 | 3.97 | 1.81 | 0.329 | 6.5/7.3 | 1892 | 83 |
| cross_distill | 695305 | 0.000 | 1.810 | 0.172 | 3.44 | 3.69 | 2.04 | 0.416 | 4.9/4.7 | 1959 | 86 |

Mean over the eight eval tasks. `first` is the first answer byte, the
binding decision; `mqar CE` is the associative-recall probe; `copy CE` is the
copy probe; `cmd CE` is the Rebar command/value battery. Per-task EM: prompt
and prompt_big solve fact_recall only (0.125 / 0.25); every memory arm is 0 on
every task.

### 5.2 Supporting 2000-step runs (interrupted run, batch 4, eval-n 24)

Different eval draw, so these rank mechanisms against each other, not
against the prompt control above.

| variant | mean CE | mqar CE | copy CE | cmd CE | sec/step | lat b1/b4 ms | RSS MB | GPU MB |
|---|---|---|---|---|---|---|---|---|
| prefix_recon | 2.104 | 7.31 | 3.13 | 2.68 | 0.107 | 2.85/2.87 | 1772 | 1390 |
| cross_deep_qk | 1.677 | 2.83 | 3.06 | 2.04 | 0.149 | 5.85/4.62 | 1822 | 1164 |
| wi_fastkv | 1.935 | 5.95 | 3.21 | 2.48 | 0.297 | 17.4/47.6 | 1908 | 1808 |

`wi_fastkv` is kept in this table because it is the delta-rule mechanism: it is
the most expressive memory and the slowest decode, and it did not beat the
cross-attention arm on any task.

### 5.3 Product-side LongMemEval, held-out split, paired per case

Shipped default: fused answer policy verify/render/trace; fields, memory,
CrossFusion, adapter and hops are opt-in and the reasoning lane is off.

| arm | EM | F1 | median latency | paired EM vs default |
|---|---|---|---|---|
| default | 0.1807 | 0.3194 | 5.91 s | - |
| fields,memory | 0.1807 | 0.3194 | 7.08 s | 0/85 changed |
| REBAR_REASON_CONTEXT=1 | 0.1807 | 0.3086 | 6.50 s | 0/85 changed |
| rc + fields,memory | 0.1807 | 0.3177 | 6.27 s | 0/85 changed |

The held-out baseline reproduces the reported 0.1807. No arm changes a
single exact match; rc+fields,memory has paired F1 delta -0.0017 (bootstrap
CI -0.0071..+0.002) and +6% median latency. The injection modes also need the
reasoning lane to do anything: without `REBAR_REASON_CONTEXT=1` the run
reports `injected 0 rows` and every prediction is byte-identical.

## 6. Which works

At 800 matched steps, none of the memory mechanisms beats the prompt control
on EM, and the parameter-matched prompt control is the best EM arm (0.031,
all of it on fact_recall). The mechanisms separate on other axes:

- binding (MQAR CE, lower is better): cross_deep_qk 3.07 < prompt_big 3.19 <
  cross_distill 3.44 < prompt 3.61 < prefix_recon 3.70.
- copy CE: prefix_recon 3.66 < cross_distill 3.69 < cross_deep_qk 3.97 <
  prompt 3.99 < prompt_big 4.18.
- command/value CE: prefix_recon 1.65 < cross_deep_qk 1.81 < prompt 1.82 <
  cross_distill 2.04 < prompt_big 2.12.
- first-byte binding average: cross_distill 0.172 > prompt 0.156 =
  cross_deep_qk 0.156 > prompt_big 0.141 > prefix_recon 0.125.
- cost: prompt_big 0.140 s/step, prompt 0.158, prefix_recon 0.164,
  cross_deep_qk 0.329, cross_distill 0.416. Decode latency follows:
  prompt 2.9 ms/token, prompt_big 3.1, cross_distill 4.9, prefix_recon 6.3,
  cross_deep_qk 6.5.

So: `cross_deep_qk` is the best memory mechanism for binding and mean CE and
the only one whose MQAR CE beats both prompt controls; `prefix_recon` is the
cheapest memory arm and the best on copy and command CE; `cross_distill` has
the best first-byte average but the worst mean CE and the highest step cost,
so distillation as configured moved the binding decision without moving the
answer. `wi_fastkv` is the most expressive on paper and the least useful in
practice at this scale (slowest decode, no task win).

None of these is a reason to replace prompt. They are reasons to keep the
cross-attention and reconstruction paths available for the serving work,
where the decoder-side cost matters and the prefix/weight trade-off decides.

## 7. Default candidate and LME evidence

There is no accuracy default to switch to on the product side. The held-out
slice is a deterministic subset of the 500 cases, and on it every opt-in
injection arm is exactly as accurate as the shipped default (0/85 EM changes)
while being slower. A full-500 run cannot recover those 85 cases, so the
exact blocker for "make injection the default" is: no measured accuracy gain,
+6% median latency, and the modes are inert without a reasoning lane that is
itself neutral on EM.

What would change this: a mechanism that improves the held-out cases rather
than re-ranking them. `cross_distill` is the only arm with a higher
first-byte binding average than the prompt control (0.172 vs 0.156), but it
has no EM and the worst mean CE, so it is a research candidate, not a
product default. The PyTorch adapter also has no serving hook in the Rust
decoder, which is a separate integration.

## 8. Residual

- EM is near zero for every arm at this scale. The 3M byte arm, 800-2000
  steps and LoRA-only adaptation are the limit, not the injection form: even
  the prompt control only solves fact_recall.
- The 16-token resampler collapses. Reconstruction raises effective rank
  (1.2 -> 3.4 in the 2000-step runs) but not task EM.
- MQAR is learned only weakly (best MQAR CE 3.07, cross_deep_qk). The arm has
  little induction-head capacity, so MQAR separates mechanisms but is not
  solved by any of them.
- `wi_fastkv` re-solves the delta on every decode step. A materialisation
  cache is the required next step before it can be a serving candidate.
- The memory-sensitivity probe read exactly 0.0 for cross variants even
  though the shuffle control proves they use context; the cause was buffer
  reuse across forwards, and the probe now clones its logits.
- Distillation weight (0.5), temperature (2.0) and start (300) were not
  tuned; the reconstruction weight (1.0) dominates the training loss (4.1 at
  step 800), so a weight sweep is the next experiment for both auxiliaries.
- One seed, short runs, a shared GPU. The ranking of near-tied arms is not
  stable; only the prompt-vs-memory gap and the LME no-change result are.

## 9. Opt-in recipe

See `inject_recipe.json`. Nothing here is a default; each variant is selected
explicitly with `--variant`, and the LME reader with `--variant ... --init`.

## 10. Files and tests

- `adapter.py`: `ReconDecoder`; `CrossFusion` rank/QK-norm; `FiLM`, `Steer`,
  `DynLowRank`; `teacher_logits` and distillation wiring.
- `weight_inject.py`: `FastKV` (delta rule, closed-form WY solve),
  `InjectedLinear` fastkv, `WeightInjector.clear_context`.
- `study.py`: the four variants, fixed eval stream, chunked eval, diagnostics,
  adapter checkpoint, safety-probe clone.
- `train.py`: fixed eval stream, chunked eval, first-byte metric, CLI flags
  for reconstruction, cross rank, QK-norm and distillation.
- `lme_eval.py`: `--variant` (loads the study config and its checkpoint) and
  `--chunk`.
- `adapter_test.py`, `weight_inject_test.py`, `wi_runtime_test.py`: hermetic
  gates for identity-at-init, gradients, per-row isolation, delta-rule
  association, teacher alignment and teacher isolation from the student.

All pass in this worktree: `adapter_test.py` 0 fail, `weight_inject_test.py`
all gates, `wi_runtime_test.py` 0 fail, `data_test.py` 0 fail.
