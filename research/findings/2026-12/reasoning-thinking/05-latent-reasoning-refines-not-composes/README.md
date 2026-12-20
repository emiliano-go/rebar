# 05 - Latent and looped computation refines; it does not compose

**Confidence:** high (multiple model families, causal interventions, theory, plus Rebar's own measurements)
**Promise for Rebar:** high - it closes a tempting but expensive research direction

## Claim

Repeated latent computation mostly sharpens an existing prediction rather than computing a new intermediate result
that later computation consumes. Pretrained looped models do not reuse their own intermediate factual states across
loops; latent-thought channels can collapse to input-independent vectors while accuracy survives; and a single
continuous thought vector provably cannot carry parallel search once the vocabulary exceeds the head width. The
valuable part of the latent budget is *stopping early*, not thinking harder.

## Cross-paper evidence

- **Do Loops Count as Reasoning Steps? (2612.25599)** - across eight open looped models from five families, a loop
  refines 42-68% of token predictions and changes the top-ranked token for only 3-22%. Of the math answers that
  loops correct, at most 16% first pass through an intermediate result. Accuracy saturates near the default loop
  count, and extending the chain of thought beats adding loops at matched compute; recurrence helps mainly under a
  token budget, where it shortens the chain at the same accuracy.
- **Depth Without Composition (2612.17704)** - on 52,827 real-fact queries and both public looped families
  (Ouro-1.4B/2.6B, Huginn-3.5B), more loops roughly quadruple single-hop atomic accuracy but conditioned two-hop
  composability never surpasses dense baselines and falls near zero on co-occurrence-free queries. Causal
  interventions show each loop recomputes from prompt-prefix states rather than reusing the previous loop's
  last-position state, and the bridge entity can be decoded across loops without being able to drive the second
  hop. After fine-tuning on fictional facts, latent accuracy on unseen compositions is still zero.
- **Rethinking Latent Reasoning Methods (2612.26220)** - forcing CODI/Coconut/SIM-CoT latent states through a
  position-specific codebook makes each position collapse to one active vector, so every input gets the same
  latent tokens, yet accuracy is retained: 41.56 vs 41.94 for CODI on Llama-3.2-1B, within 0.7 on three other
  backbones. Anti-collapse remedies fail and larger codebooks do not help monotonically. The controls say the
  latent *rollout* matters during training, not as an input-dependent channel at inference; a deterministic
  prefill reproduces rollout accuracy at 0.67x the time.
- **Structural Limits of Parallel Search in Continuous CoT (2612.26327)** - under single-vector continuous-thought
  recurrence, answer-level supervision drives effective breadth to 1 once |Vocab| > h+1; full-frontier
  supervision stalls at a finite Pareto point; bypassing condensation through depth needs L = Omega(k) serial
  layers. Measured effective rank on Pythia and Qwen2.5 is 15-24. The constructive parallel-BFS proofs live in the
  small-vocabulary, trained-from-scratch regime.
- **LiTe (2612.12575)** - across 20 frozen latent-CoT models (five backbones, four methods), accuracy is within
  0.5 points of its full value after about two thirds of the latent steps, and per-question perfect stopping would
  cut 58% of steps with identical answers. A logistic probe with d+1 parameters cuts 30% of steps on average (up to
  73%) while losing 0.31 points, beating methods that retrain the backbone.
- **Geometric Decomposition of Reasoning Logic (2612.28819)** - outcome-only latent training collapses intermediate
  states toward an "ideal exit", which is ill-conditioned for hard problems; a geometry-aware auxiliary objective
  (align the principal direction with the teacher CoT, expand the orthogonal subspace) gives 12.7-35.5% relative
  Pass@1 improvements on difficult math.

## Local evidence (Rebar's own measurements)

`research/THINK.md` measured this on the 3.08M arm before the literature above was read:
- frozen-arm think modes all lost on the 120-row decoder sweep: off 64/120, whole-stack damped 6/120 (-58),
  damped mid-window 34/120 (-30), anchored damped 56/120 (-8), at 2-3x latency;
- a trained retrofit installed the mechanism (within noise of plain at K<=6) but never gained: K=1 64, K=2 65,
  K=3 64, K=4 62, K=6 61;
- the remaining errors were not depth-bound (oov/oov_edit 0/20 under every mode and checkpoint).

`research/REASON_METHODS.md` reached the same conclusion from the serving side: longer CoT, pause tokens and
latent thoughts require training the arm to use them, and the measured wins came from symbolic verification and
decomposition instead.

## Synthesis

Every paper finds the same asymmetry: latent steps improve *the current prediction* and save tokens, but they do
not build reusable intermediate state for later steps. The strongest evidence is causal, not correlational -
intervening on the recurrent state does not change the second hop, and quantizing the latent channel to a constant
does not change the answer. This is consistent with Rebar's own null: recurrence was trainable but bought nothing
on a task whose errors were copy-bound rather than serial-composition-bound. The remaining legitimate use of
latent compute is adaptive stopping, which is cheap and measurable.

## Applicability to Rebar

- Do not build a latent-reasoning organ for the 3M arm. The evidence says it would be a trained refinement that
  costs latency and adds no composition.
- Do consider a *stop head*: a d+1 logistic probe on the decoder's hidden state can cut steps with a bounded
  accuracy loss, and Rebar's decoder is the bottleneck for latency.
- If a token-budgeted task appears (long request under the 120-byte serving cap), recurrence is the one setting
  where it can pay by shortening the chain - but the measured intent task showed no gain, so gate it on a task
  whose errors are serial-composition-bound.
- Explicit tool steps are Rebar's composition mechanism; every hop should be a call with an observation.

## Expected gain / risk

- Gain: high decision value (saves a multi-week direction); a stop head is a small, safe win.
- Risk: latent reasoning might work for a *different* task (long-form document reasoning, where the 32k hybrid model lives); do not overgeneralize the null to the base model.
- Risk: the looped-model evidence is from pretrained looped LMs, not from a retrofitted 3M arm; Rebar's own retrofit null narrows but does not close that gap.

## Open questions

- Would a stop head on Rebar's decoder preserve the battery at 2-3x fewer decoder steps?
- Is there a task in Rebar's suite where errors are serial-composition-bound rather than copy-bound? (The dependent compound slice is the candidate.)
- Can a latent step carry a tool observation (structured state) rather than a hidden vector? That is a different mechanism from Coconut.
