# Pre-registration: JEPA as a Rebar organ (memory/embedding) vs matched baselines

Date: 2026-12-21. Author: subagent session. Worktree: `/data/agent-work/wt-jepa-research`
(branch `research/jepa-rust`, base `545a45a1`). Product tree untouched.

This file is written **before** any training run. Every threshold below is fixed
here; results are reported against it in `REPORT.md`, including misses.

## 0. Question split

Two questions, deliberately kept apart:

- **Q-LM**: should JEPA replace or reshape Rebar's byte LM / output interface?
- **Q-ORGAN**: should a JEPA-style latent encoder become an *organ* (embedding,
  retrieval, planning) next to the LM?

This pre-registration covers **Q-ORGAN**. Q-LM is answered in `REPORT.md` from
the literature plus earlier in-repo measurements; no new LM training is run.

## 1. Three organ candidates, scored before prototyping

| organ | what JEPA would add | data available here | baseline available | integration cost | verdict |
|---|---|---|---|---|---|
| (1) image | latent visual encoder for image search/similarity | no image corpus or CLIP/SigLIP weights in this checkout; RTX 3070 present but no vision stack offline | CLIP/SigLIP (not installable offline) | high: new product surface, OCR/QA bridge to text decoder | **reject for this prototype** (blocked on data/weights; not on the idea) |
| (2) memory/embedding | non-collapsed semantic embedding of docs/records/tool traces for retrieval and span linking | real intent corpus: 3,064 train / 700 val rows with tool+action+args; byte-level | hashed n-gram router (`organ/dense_route.py`), AR-trained encoder | low: one pooled vector, no new surface | **prototype this one** |
| (3) planning/action | latent intent-to-action operator that ranks tool calls/arg plans | same corpus, but single-turn and one gold action per row: no candidate set or multi-step trace to plan over | AR classifier | medium-high: needs a planner loop and serialized tool-call evaluation | defer (data does not contain planning traces) |

Why (2): it is the only candidate with real rows, a local non-JEPA baseline, and
a decision that changes Rebar's serving path (retrieval/span-linking embedding).
It also directly targets the known wall: the 3.08M byte arm already reaches
93.4% tool-family on real-arm probes, while arguments and the output interface
remain the weak point. An embedding organ is judged on retrieval/EM, not on
generating bytes.

What JEPA is **not** good for here, stated up front: direct byte generation
(it predicts latents, not text), OCR (it is not a recognizer), and unproven
language/code quality claims. The December "JEPA solved" post has no paper,
code or weights as of 2026-12-18; it is treated as a rumor, not evidence.

## 2. Falsifiable hypothesis

**H1**: adding a JEPA-style latent-prediction objective (predictor in latent
space, EMA target encoder, SIGReg anti-collapse) to a small byte encoder
improves the *linear separability of tool+action* from its pooled representation
on held-out paraphrase families, compared with a matched next-byte AR encoder
trained on the same data, steps and encoder.

**H0**: it does not; any observed difference is seed noise or the extra
parameters/compute, not the latent-prediction objective.

## 3. Data and splits

- `research/jepa/data/train.jsonl`: 3,064 rows (2,664 positive + 400 `none`),
  14 `tool.action` classes, split by paraphrase template family and argument pool.
- `research/jepa/data/val.jsonl`: 700 rows (600 positive + 100 `none`).
- Source: seed 20261215 build from `training/intent_data.py` (see
  `research/jepa/data/README.md`). Copied into this worktree; no re-generation.
- Text view: `text` bytes, truncated to 96. Target view: `target` bytes,
  truncated to 64. Byte ids 0..255. No tokenizer.

## 4. Model (all arms share the same encoder class)

Tiny byte encoder implemented in pure Rust (no external crates):

- byte embedding 256 x d, learned position embedding 96 x d, d = 64;
- 2 blocks, each: RMSNorm -> causal depthwise conv (width 3) residual ->
  RMSNorm -> MLP (64 -> 128 -> 64, ReLU) residual;
- final RMSNorm; pooled representation = hidden at the last non-pad byte
  (causal) for the text view.

Heads / arms:

1. `ar`: byte LM head 64 -> 256, next-byte cross-entropy on the text view.
2. `jepa`: predictor 64 -> 128 -> 64 (ReLU), target = EMA copy of the encoder
   (momentum 0.99), loss = MSE(pred(pool(text)), sg(pool(target))) + 1.0 * SIGReg
   on the text pooled embeddings.
3. `ar_jepa`: arm 1 + 0.5 x arm 2's JEPA term (same SIGReg).
4. `jepa_nosig`: arm 2 with SIGReg weight 0 (collapse diagnostic, not a decision arm).
5. `ar_ctrl`: arm 1 + 0.5 x MSE(pred(pool(text)), sg(pool(target_shuffled_in_batch))).
   Controls for extra parameters and compute.

All arms: batch 32, 4 epochs over 3,064 rows (384 steps), Adam lr 1e-3,
gradient clip 1.0, no schedule, same seed per run. Seeds: 1234, 1235, 1236
(3 runs per arm). SIGReg: 64 fixed random unit directions, 17 quadrature points
in [0.2, 3.5] weighted exp(-t^2/2), projections standardized with the mean/std
treated as constants in the backward pass (documented approximation; the
forward statistic is the usual Epps-Pulley one).

Parameter counts are printed by the binary and reported; the encoder is exactly
matched across arms, only heads differ.

## 5. Metrics (computed on the 700 val rows, frozen encoder after training)

Primary (decision):
- **P1** tool+action top-1 (14 classes) from a closed-form ridge probe
  (lambda = 1.0, features standardized) on pooled text representations.

Secondary (reported, not decisive):
- S1 tool-family top-1 (7 classes), same probe.
- S2 recall@3 for tool+action.
- S3 paraphrase pair R@1: cosine(text rep, target rep) nearest among the 600
  positive val targets.
- S4 val bits-per-byte for arms with a CE head.
- S5 participation ratio (trace^2 / Frobenius^2 of the val covariance) and
  minimum per-dimension std: collapse check.
- S6 SIGReg value on val embeddings.

Probe is trained on train rows and evaluated on val rows only; no val row is
used for any training decision.

## 6. Decision rule (fixed now)

- **K1 (collapse kill)**: any JEPA seed with participation ratio < 8 of 64 or
  min per-dim std < 0.02 on val -> the JEPA objective is unstable at this scale.
- **K2 (primary go)**: mean over 3 seeds of (P1 _ar_jepa_ - P1 _ar_) >= +3.0
  points, at least 2/3 seeds positive, and the `ar_ctrl` mean gain < +1.0 point.
- **K3 (LM-cost guard)**: mean val BPB of `ar_jepa` minus `ar` <= 0.05.
- **K4 (representation-only viability)**: `jepa` P1 >= `ar` P1 - 3.0 points.
- **GO**: K1 not triggered and K2 and K3 hold. Verdict is at most "test further
  at 10-100M organ scale", never "adopt": this prototype has ~10^5 parameters and
  one corpus.
- **NO-GO / KILL**: otherwise. Report which criterion failed with exact numbers.

Power note: 700 val rows give roughly 1.7 points binomial SE near 70%; 3 seeds
and the +3.0 point threshold are set to avoid chasing noise, but a +3 point mean
is still weak evidence. The control arm and the BPB guard are there to catch
"more parameters/compute" and "worse LM" explanations.

## 7. Numerical / parity checks required before the decision run

- finite-difference gradient check of every parameter tensor on a tiny model
  (d=4, 1 block, batch 2, length 5), max relative error < 1e-2 in f32;
- SIGReg(unit Gaussian sample) < SIGReg(constant sample) and finite gradients;
- EMA update equals the closed form after n steps;
- same seed -> bit-identical loss;
- ridge probe returns 100% on a linearly separable synthetic set;
- softmax rows sum to 1, causal conv has no future leakage.

## 8. Compute budget

CPU only (the box has an RTX 3070, but the prototype is deliberately CPU and
pure-Rust for reproducibility; the model is ~10^5 parameters). Expected: under
10 minutes for 15 runs, single process. Wall time and per-step time are measured
and reported. If a run exceeds 30 minutes, stop and report the compute blocker
instead of faking a result.
