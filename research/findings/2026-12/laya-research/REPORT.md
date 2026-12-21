# Laya → Rebar research report

Read-only copy: `/data/agent-work/wt-laya-research/repo` (clone depth 50).
Upstream `https://github.com/NandhaKishorM/laya`, HEAD `9b405a99f7b0de710d5bb27ff2621a7f86ef7db6`
(2026-12-20, pyproject version 0.6.0). Nothing in Rebar was edited, pushed or restarted.

## Snapshot

- **Licence.** Apache-2.0 (`LICENSE`); HF card `license: apache-2.0`, tag `commercial-use`; no NOTICE file.
  Base encoders: ModernBERT-large Apache-2.0, mmBERT-base MIT, Qwen3.5-0.8B Apache-2.0; `vegaml` Apache-2.0.
  Rebar is MIT, so copied Apache code must keep its notices; architecture ideas carry no licence.
- **Paper.** M, N.; M, A. *From Laya to Vega: Open Non-Autoregressive Decision Models with
  Calibrated Probabilities*, Preprints 2026, 2026110781, doi:10.20944/preprints202611.0781.v1.
- **Shape.** A pretrained bidirectional encoder + a small decision head. No text generation.

## What Laya is (read from source)

- **DecisionModel** (`laya/common.py:740`): HF encoder → 2-layer pre-norm transformer head (`nhead=d//64`,
  ffn=4d) → type embedding (3 types) → per-option scorer `LayerNorm→Linear(d→d)→GELU→Linear(d→1)` →
  softmax over option markers. A separate act head `Linear(d+4→256)→GELU→Linear(256→n_act)` reads
  `[CLS]`, top-1, top-1−top-2, entropy and option count. Temperatures per type/option-count bucket.
- **Why non-autoregressive:** every question and every option is a marker in one sequence; one forward
  pass scores all options of all questions. Cost is constant in the answer, not in its length.
- **Typed API.** `choice` (label → description criteria), `score` (ordinal levels → expected level),
  `noul` (two slots `[false,true]`, returns P(true)). `labels` changes only the model-facing text.
  `decide(schema=...)` maps JSON-schema/pydantic fields to those three primitives.
  `predict_batch`, `predict_long`, `predict_shortlist`, `predict_tournament`.
- **Checkpoints.** Three encoders in `convaiinnovations/laya`: `english` (ModernBERT-large, 28×1024,
  512 tok), `multilingual` (mmBERT-base, 22×768, 1024 tok), `typed-decisions` (ModernBERT-large,
  1024 tok). Measured English weights: **421,293,830 params** (encoder 394,781,696; head 26,512,134),
  `model.safetensors` 842.61 MB; all three checkpoints 2,372.6 MB. The 322M multilingual figure is
  the docstring's, not weighed here.
- **Training.** RLCD (`laya/train.py:499`): policy gradient over Gaussian-perturbed detached logits,
  reward = strictly proper score (log + 0.5·spherical, + RPS for `score`), plus soft cross-entropy.
  English run: 7,313 updates, 1 epoch, 1.96 h on one GPU. Multilingual: 15,987 updates, 4 epochs, 4.97 h.
- **Router** (`laya/router.py:611`). Lazy LRU (default keeps 2), precedence
  `model > task > vega lane (media/fitted heads/ >8192 tok) > workflow > vega_default > lang > lang_guess >
  script/language detection > default`. Detection is pure-Python script ranges + function-word
  heuristics (<0.5 ms), with a `lang_guess` seam for a real LID model. Per-checkpoint hub revision and
  SHA-256 pinning, hooks, Ed25519-signed policies.
- **Language coverage.** 51 languages benchmarked: multilingual usable (>3× random) on 48/51, English
  on 23/51. English checkpoint collapses off-English while confident (Khmer 0.000 accuracy at 0.952
  raw confidence; 0.705 served). The router exists because confidence cannot catch that.

## Measured here

Environment: English checkpoint `convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`,
isolated venv, CPU, Python 3.14.10, torch 2.16.0+cpu, transformers 5.27.1 (newer than the repo's pinned
4.57.1 stack), OMP 8 threads, load average 11-22 on 16 cores. Every run exited 0.

Task: Rebar `tool_system/paraphrase_battery.json` (188 rows: 170 recall, 18 must-refuse) and its
`check` fields. Baseline, documented not rerun: Rebar deterministic routing **169/170 recall, 18/18
precision**.

| Test | Result |
|---|---|
| choice, 6 tools, short option text | **0.8353** recall top-1 (meetings 24/24, meds 4/4, books 4/4, expenses 47/48, shopping 63/86, facts 0/4) |
| choice, 6 tools + `none` | **0.4588** recall, **1.000** precision-none; `none` chosen on 110/170 real requests (shopping 73) |
| choice, all 33 tools + `none` | **0.1529** recall, **0.000** precision-none; `contacts` chosen 155 times |
| choice, 33 tools, no `none` | **0.1529** recall (so `none` is not the cause of the collapse) |
| tournament over 33 tools (groups of 16, then finalists) | **0.8235** recall, 1.847 s/item (vs 0.1529 plain) |
| choice 6 + separate `noul` refusal gate | **0.8176** recall, **0.0556** precision-none (the gate almost never refuses) |
| argument value: choice and `noul`, 112 cases (gold + 3 same-field decoys absent from the text) | **1.000** choice top-1, **1.000** `noul` top-1, **1.000** pairwise; amount 28, item 52, title 12, who 20, each 1.000 |
| linear probe, mean-pooled last hidden state, 5-fold | **0.984** accuracy / 0.9887 macro recall (7 classes) |
| same probe, folds grouped by (tool, action, check) | **0.7074** accuracy / 0.4533 macro recall (7 classes); 6-tool subset **0.7882** / 0.4242 |
| CLS probe, 5-fold | 0.7553 accuracy / 0.6956 macro recall |
| single-request latency, 7 options, 12 calls | median **0.576 s**, p90 0.653, min 0.518, max 0.690 |
| batched throughput | 0.336 s/item (C6) to 1.467 s/item (C34) |
| unseen tool `cellar` (description only), 4 sentences | **4/4 among 6 tools + cellar** (P 0.85-0.99); **4/4 among 33 tools + cellar** (P 0.65-0.99); 0/4 without the cellar option |

Prompt sensitivity is large: in a 20-item pilot, long option text (keywords + fields) scored 0.20 on
6 tools vs 0.85 for `name: description`; adding `none` scored 0.0. The ungrouped probe number is
paraphrase leakage: the same request's wrappers/typos land in both train and test. The grouped probe is
the honest one.

## Skeptical read of the claims

The README is unusually self-critical and my measurements agree with it: the base checkpoints are
near chance zero-shot on a new decision task (repo: 0.362 vs 0.318 random, 0.461 majority), the 0.766
typed-decisions figure comes from a checkpoint fine-tuned on that benchmark's training split, >20-option
choice is a known architectural limit (Banking77 0.425 vs 0.870 for Jev), position bias is measured, and
`noul` follows its labels on the English checkpoint. None of the headline numbers transfer to Rebar
zero-shot. What does transfer is the interface and the training recipe.

## Fit to Rebar

**Take (architecture/interface/training).**
1. **Typed output instead of serialization.** Per turn ask a fixed sheet: tool choice over shortlisted
   candidates; refusal as its own `noul`/act head; per-field `present` `noul`; per-field value choice
   over input spans (the copy/pointer candidates Rebar already has); an ask/act/decline act head.
   This attacks the measured BFCL bucket (args 23.0%, args|action 33.3%, wrong_args 184/400) without
   generating JSON.
2. **Marker-scoring head + proper-scoring RLCD loss.** At d=128 a scorer, type embedding, act head and
   two 128-d head layers are well under 0.5M parameters, so Rebar stays near 3.5M. The reward is a
   strictly proper score for choice/score/noul, which trains calibration, not just accuracy.
3. **Separate act/abstain head** trained with act costs, rather than a hand threshold.
4. **Calibration as a first-class step**: temperatures per (type, option count), abstention threshold at
   a target error rate, conformal set + `route` (the vega design), ECE as a CI gate.
5. **Option-order robustness**: `option_layout: parallel` (options share position ids, cannot attend to
   each other) makes choice permutation-invariant; `option_order` averaging is the stopgap.
6. **Router/fitted-head pattern**: tiny per-workflow heads selected by exact question content, LRU
   checkpoint/head management, explicit overrides, digest pinning. Scaling Rebar by many small heads
   is more plausible than by many 421M encoders.
7. **Shortlist/tournament for high cardinality**: measured, 33-tool tournament 0.8235 against 0.1529
   single-pass, no embedder needed (2 passes for 33 labels). This is the mechanism that makes a large
   tool registry usable.
8. **Description-only tool registration**: a tool with no keywords at all (cellar) was routed 4/4
   among 33 tools when its one-line description was an option. Rebar's registry needs hand-written
   keywords for that case.

**Do not take.**
- The 421M/322M checkpoints or the 0.8B vega reader: 137× Rebar's parameters, ~0.6 s vs ~5 ms CPU, and
  a torch/transformers/vegaml dependency footprint Rebar does not have.
- `none` as a choice option, or `noul` as a zero-shot refusal gate: measured collapses above.
- Single-pass choice with 30+ options, or zero-shot use on Rebar's domain without fine-tuning.
- Probabilities as confidence: the English checkpoint ships an invalid `choice:11+` temperature
  (0.1006 clamped to 0.5, with a load warning).

## Against Rebar's existing probe/pointer/memory work

- **Probe.** The brief's ~93% tool-family probe for Rebar's 3.08M model beats Laya's zero-shot 83.5%
  (6 tools) and the honest grouped probe 78.8%. The 421M encoder is not a better tool-family reader on
  this battery. The ungrouped 98.4% is what a leaky probe would have claimed.
- **Pointer-copy.** Rebar's pointer head already copies spans at ~5 ms; Laya selects argument values
  perfectly but only over 2-5 candidates and at ~0.6 s. No reason to replace the pointer.
- **Memory answer selection.** Same primitive (choice over candidate memories, or `noul` per memory),
  so the measured limits apply: reliable for a few well-separated candidates, collapses with dozens,
  and needs a separate no-answer gate. Not measured locally (no LongMemEval data in this checkout; and
  the shell became unavailable before a run).

## Follow-up: typed head on Rebar's own hidden states (measured)

Pre-registration in `/data/agent-work/laya-rebar-head/PREREG.md`, written before the run and not
committed to Rebar. Frozen `rebar-intent-v3d.pt` (3,079,826 params), 188 battery rows, 5 folds
grouped by (tool, action, check) / precision text, 40 epochs fixed, no test-fold early stopping.
Head: 2 transformer layers at 128-d over the cached sequence, shared marker scorer for 6-tool choice
and a 2-slot refusal question, act/abstain head over pooled state + choice features; RLCD proper
reward + soft CE. **422,339 head params, 0.93 ms head, 21.9 ms encoder (101 bytes) → ~22.8 ms/turn.**

| | pre-registered gate | result |
|---|---|---|
| 6-tool top-1 | GO ≥ 0.95, KILL ≤ 0.85 | final layer **0.7000** (per fold 0.333 / 0.867 / 0.344 / 0.750 / 0.912); layer 2 **0.7941**; layer 4 **0.8588**; layer 6 **0.8294** |
| precision-none (act or noul) | GO ≥ 0.90, KILL ≤ 0.70 | final **0.3889**; layer 4 (best tool) **0.7222** |
| latency | ≤ 50 ms | **~22.8 ms, passes** |

Argument-value head, same rows (72 of 112 cases with 4 candidates), choice / noul / pairwise:
layer 2 **0.0972 / 0.1806 / 0.4167**, layer 4 **0.0694 / 0.2361 / 0.4074**, layer 6
**0.1111 / 0.1250 / 0.3194**, final **0.0556 / 0.1528 / 0.4028**. Laya zero-shot on the same
candidate construction was 1.000 / 1.000 / 1.000.

Verdict: **line closed, do not ship.** Best tool result is layer 4 at 0.8588 (above the 0.85 kill
line but far below the 0.95 gate, fold spread ~0.11); the argument head is at or below chance. The
frozen 3.08M representation is the practical limit for this interface at 188 rows. Diagnostics: a
ridge probe on mean-pooled Rebar states under the same grouped folds scores **0.5053** accuracy /
0.3619 macro recall; a CE-only ablation of the tool head scores **0.7471** top-1 / 0.6667
precision-none, so the RLCD term is not the limiting factor. With 188 rows (18 must-refuse) and rare
tools of 4 rows, some folds have no training example of a class at all; more data could change that,
but no bounded check here does. Reference: Laya zero-shot 0.835 / 0.459 / 0.056, Rebar routing
0.994 / 1.000.

## Open / blocked

- **vega path not run.** Needs `vegaml>=0.20.8` plus the Qwen3.5-0.8B reader (~1.6 GB). It is also a
  frozen 0.8B LLM, so it does not fit Rebar's budget. Minimal runnable experiment: install vegaml,
  `laya.Agent(vegaml=True)`, one decision, report latency and RSS.
- **Multilingual checkpoint not downloaded**, so 322M is unverified.
- **No Laya fine-tuning run.** CPU-only and 421M make it slow; the recipe is the takeaway, not the checkpoint.
- **Unseen-tool test** (`exp/exp_unseen_tool.py`): cellar as a description-only option was picked
  4/4 among 6 tools and 4/4 among all 33, and 0/4 when absent. So a new tool can be routed from its
  description alone, which is the case Rebar's keyword vocabulary cannot cover without editing the
  entry. It does not rescue selection among existing tools (33-tool battery 0.1529).
- **Shell tool failure (resolved).** From ~19:10 to ~19:20 the `bash` tool returned
  `UNKNOWN: unknown error, write` for every command while read/write and running jobs kept working.
  It cleared without intervention; the unseen-tool and head runs happened after it.

## Next runnable experiment

The head experiment is done and killed on accuracy. The next question is whether the limit is the
representation or the 188 rows: re-run the same grouped-CV head with (a) hidden states from earlier
Rebar layers (the final normed state may be too task-specific), and (b) 5-10x more labelled rows from
Rebar's existing batteries. Gate stays 0.95 top-1 / 0.90 precision-none; if neither moves past 0.85,
the frozen 3.08M encoder is the limit and the decision interface should wait for a larger Rebar.

## Artifacts

`exp/tool_choice_results.json` (long-option pilot), `exp/tool_choice_v2_results.json`,
`exp/arg_span_results.json`, `exp/probe_results.json`, `exp/probe_grouped_results.json`,
`exp/probe_grouped6_results.json`, `exp/c33_tournament_results.json`.
