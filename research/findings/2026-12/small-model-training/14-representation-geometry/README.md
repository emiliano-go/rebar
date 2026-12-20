# 14 - Representations know more than behavior, and the useful direction is not the full difference

**Confidence:** medium-high (three independent studies with probes and interventions; one at GPT-2-small scale)
**Promise for Rebar:** medium - cheap diagnostics (probes) and a principled way to choose adaptation targets.

## Claim

A model's behavior is a weak readout of what its hidden states represent. Linear probes recover the
correct answer at 88-91% balanced accuracy on a causal-reasoning task where the same models answer at
chance; a probe on pruned models recovers knowledge that the multiple-choice format has lost. The
geometry is also functional: transformers compute in a subspace held nearly orthogonal to the readout
direction and commit to the answer late, and forcing the geometry changes what the model can do without
necessarily changing benchmark scores. When adapting representations across domains, the full
representation difference mixes task-relevant signal with identity information (language, format);
steering along the estimated performance component transfers better and preserves identity.

## Cross-paper evidence

- **Off-Axis, On Purpose (2608.10251)** - in 12-layer GPT-2-small-class models (9 seeds), attention
  writes stay ~83 degrees off the readout at every depth (75-96 range), and the answer arrives on-axis
  late (first top decoded token at layer 9 of 12 on average; 39% of positions only at the last layer).
  Rotating attention values onto the readout is 64-84x more damaging than a matched random rotation, and
  the damage runs entirely through cross-token mixing: the off-axis subspace insulates composition from
  the vocabulary. One rotation fitted to the token stream, never to the concepts, carries the concept
  constellation layer to layer at R^2=0.93. Pressing every layer onto the readout matches baseline
  perplexity/LAMBADA/BLiMP while cutting the effective concept workspace from ~25 to 14 dimensions.
  Prescribing the geometry through the loss collapses 6 of 8 seeds; inserting one fixed rotation at the
  phase boundary reaches baseline quality in 7 of 8 with twice the baseline effective dimensionality.
- **Are Correct Causal Answers Decodable Even When Model Behavior Is Weak? (2612.13667)** - on
  Corr2Cause with Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, a linear probe at the hypothesis end
  reaches 91.2% and 88.3% balanced accuracy, while the models themselves answer at 50.0% (Llama answers
  No to everything) and 53.0% (Qwen). A TF-IDF text control reaches 74.9%, so the probe exceeds a pure
  surface baseline by 16.3 and 13.4 points. Premise-end probes are only 55.1%/55.2%: the answer-specific
  information appears after the hypothesis is read.
- **MAPP (2612.15402)** - cross-lingual representation differences decompose into a language component
  and a performance component. Steering along the full difference erodes output-language identity and
  yields smaller performance gains than steering along the estimated performance component. A nonlinear
  cross-attention probe trained on parallel text with machine-translation performance gaps as
  supervision correlates with downstream MASSIVE F1 gaps at r=0.52, versus r=-0.07 for a mean-shifted L2
  distance baseline. Alignment guided by the probe outperforms distance-based and contrastive alignment
  on three tasks while preserving output language.

## Synthesis

The three papers use the same tool - a linear or nonlinear readout of hidden states - for three different purposes: understanding depth (where commitment happens), diagnosing behavior gaps (what the model knows but does not say), and choosing an adaptation direction (what to align). The consistent finding is that the raw representation difference is not the right target: it contains identity and format information that confounds both measurement and transfer. Decompose first, then act.

## Applicability to Rebar

- Use linear probes as a cheap diagnostic on Rebar's hidden states: can a probe recover the tool intent or the answer span when the model's output is wrong? If yes, the bottleneck is the readout/decoder (grammar, verifier), not the representation - and that is a harness fix (finding 10).
- When adapting Rebar to a new domain or language, align on the performance-relevant component, not on full hidden-state distance; otherwise you may destroy the output format identity (e.g., the JSON/tool-call structure).
- Expect benchmarks to miss internal changes: the workspace-dimension result is a warning for any compression or early-exit change evaluated only by perplexity.
- Probe accuracy is also a useful model-selection metric when the task accuracy is at chance and noisy.

## Expected gain / risk

- Gain: better diagnosis and better adaptation targets; probes are cheap on CPU.
- Risk: decodability does not imply the model uses the feature (the causal-reasoning paper says so explicitly). A probe finding must be confirmed by an intervention before it changes the architecture.

## Open questions / contradictions

- 2608.10251 finds the off-axis geometry is functional and that forcing it through the loss fails; 2612.15402 finds that steering along a component works. The difference is the target: a fixed rotation at a boundary vs a learned performance direction. Both agree that naive full-representation pressure is harmful.
- The probe-behavior gap could reflect a readout bottleneck or a genuine lack of integration; the causal-reasoning paper cannot distinguish them.
