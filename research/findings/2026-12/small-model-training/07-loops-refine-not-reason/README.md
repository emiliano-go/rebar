# 07 - Loops refine an answer; they do not add reasoning steps

**Confidence:** high (an intervention study on pretrained looped models, a survey, a 3-seed BabyLM study, and a distillation study)
**Promise for Rebar:** medium-high - if loops are ever added to the 3M decoder, this sets the expectation and the exit criterion.

## Claim

A looped transformer applies a shared block repeatedly. It is tempting to read each application as a
silent chain-of-thought step. Intervention studies say otherwise: later loops mostly sharpen a
prediction that is already there (raise its probability, keep top-1) and rarely change it. Accuracy
saturates near the default loop count, and at matched compute a longer explicit chain of thought buys
more than more loops. Looped models still help when the token budget is constrained (fewer generated
tokens for the same accuracy), and their gains can be captured in a feed-forward student by unrolling and
distilling.

## Cross-paper evidence

- **Do Loops Count as Reasoning Steps? (2612.25599)** - across pretrained looped models (Ouro, Inkling,
  Dory, Parcae), "a later loop refines an existing prediction far more often than it changes it: in every
  model it keeps the top-ranked token and raises its probability for 42% to 68% of generated tokens and
  replaces it for 3% to 22%." Math accuracy saturates near the default loop count, and the top token
  stabilizes whether the hidden state converges, drifts or cycles. "Of the math answers that loops
  correct, at most 16% first pass through an intermediate result." Extending CoT raises reasoning
  accuracy more than adding loops at matched compute; recurrence remains effective when reasoning
  length is constrained.
- **Looped Transformers: Architecture, Training, and Inference (2611.35712)** - a survey. It highlights
  that "the benefits of parameter sharing depend on resource constraints and evaluation metrics, while
  reductions in recurrent computation do not necessarily translate into practical efficiency gains."
  On one Huginn checkpoint, raising recurrence from 8 to 16 to 32 iterations improves HellaSwag
  normalized accuracy 58.54% -> 64.67% -> 65.21%, with clear diminishing returns between 16 and 32.
- **Loop Before You Leap (2611.06206)** - BabyLM, 100M words, three seeds. A 12-layer stack repeated
  four times exceeds a standard 48-layer transformer by 5.4 BLiMP points at matched inference compute,
  but beats a parameter-matched 12-layer model by only about one point, and that is uncertain. In
  multimodal training the looped advantage is 3.7 points while both architectures lose about 3.8 BLiMP
  points from the data change.
- **Trading Loops for Layers (2612.26865)** - unrolling a pretrained looped model's loops into untied
  copies and distilling gives students that exceed the teacher at the same number of layer evaluations;
  a 12-step student trained only on a 32-step teacher's outputs matches the teacher at 32 steps, while a
  shared-adapter looped control falls behind at 12. The price is weight memory (four block copies for
  Ouro). Gains are largest on multiple choice and the 72-layer student still trails the 3-loop teacher
  on generative reasoning.

## Synthesis

Loops are a compute-allocation device, not a composition device. They buy effective depth and can save
generated tokens, but they do not synthesize new intermediate results reliably, and the marginal loop
saturates quickly. When a looped model does help, much of the benefit can be transferred to a plain
stack by distillation - which is attractive at 3M because a small unrolled student is cheaper to run
than a looped one.

## Applicability to Rebar

- If Rebar adds recurrent depth, set the exit criterion by validation accuracy saturation, not by a fixed
  loop count; report accuracy vs loops.
- Prefer loops when the constraint is decoding length/latency (fewer bytes emitted), not when the task
  needs multi-step composition. Rebar's 128-byte window and organ-based evidence mean composition is
  usually handled outside the decoder; loops would be for repair refinement, where refinement is exactly
  what loops do well.
- If a looped variant wins, distill it into an unrolled feed-forward student before shipping: same
  accuracy at fewer sequential dependencies, and the 3M model can afford the extra copies only if the
  total stays within the 11.8 MiB budget.

## Expected gain / risk

- Gain: avoids over-investing in loops; provides a cheap distillation path if loops do help.
- Risk: the intervention study covers large pretrained looped models, and the BabyLM study found only a
  small gain over a parameter-matched baseline. At 3M, the expected gain over a parameter-matched
  non-looped model is small.

## Open questions / contradictions

- 2612.25599 says loops are not reasoning steps; 2612.26865 says loops can be distilled into layers that
  outperform the teacher at equal layer evaluations. These are compatible: the loop's function is
  computable by an unrolled stack, which is evidence against a special "reasoning" role.
- Whether loops help compositional generalization at tiny scale is exactly the question 2612.15632
  addresses (finding 08): with the right consistency objective, a looped net can extrapolate far past
  its training depth.
