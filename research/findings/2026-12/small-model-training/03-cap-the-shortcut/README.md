# 03 - Cap the shortcut during training, or the recurrence learns nothing

**Confidence:** medium-high (two pretrained-hybrid studies with causal fixes, one long-context mechanics study; all far above 3M)
**Promise for Rebar:** high - a concrete, cheap training intervention for the slow path and for organ dropout.

## Claim

When full attention is available during training, the recurrent layers receive almost no gradient
signal for long-range recall, because attention already copies the answer. The recurrence is not
incapable; it is unexercised. Restricting the attention window during training - stochastically, so the
model cannot tell which tokens will be visible at inference - forces the recurrent path to carry the
information, and recall improves dramatically with a small number of tuned parameters. The same logic
applies to Rebar's organ: if the organ is always mounted during training, the network will never learn to
work without it, and it will fail when the organ is unavailable or when the evidence must be held in the
window.

## Cross-paper evidence

- **Attention Spoils Recurrence (2612.21548)** - proves that exact attention copying drives recurrent
  gradients exponentially to zero (Theorem 3), then fixes it with M1: randomly capping the attention
  window during training. M1 "matches two-pass restricted-attention training in expectation at half the
  student forward passes." Tuning only 0.20%-0.38% of parameters (recurrent and output head) with
  attention frozen lifts W=256 retrieval on 2K-4K tasks from 10.4% to 99.0% (100% at 4K), and doubles a
  four-sink baseline on a LongBench subset from 10.49 to 21.53 F1. The same cap cuts 64K cache memory
  36.5x (2097.5 -> 57.5 MiB per sequence) with 2.55x batch-scaled decode throughput.
- **Do Linear Layers Really Remember? (2612.20573)** - FK2R, a distillation that masks the softmax
  prefixes while anchoring the trunk, makes the recurrent path usable: RULER-8K 73.37 (+8.52 over FLA
  GDN), RULER-32K 53.76 (+9.62), MMLU 57.40 (+7.31), GSM8K 54.36 (+10.84), with 64K memory and prefill
  latency below native attention at a quarter of the KV cache. Before the intervention the same models
  had zero standalone exact recall.
- **Mechanics of Long-Context Hybrid Models (2610.10114)** - SWA hybrids show a "Short-Context Learning
  Trap", "Short-Window Weariness" and "Long-Window Laziness" and need enlarged windows during continual
  pretraining, while linear-attention hybrids benefit more from long-context continual pretraining
  ("Seesaw Effect"). Training window and evaluation window must be treated as separate design choices.

## Synthesis

The three papers describe one mechanism from three sides: a shortcut that is always available is
learned, and the harder path atrophies. The fix is not more capacity but a training distribution in
which the shortcut is sometimes absent. The magnitude is large (10.4% -> 99.0% recall, 2x LongBench)
relative to the number of parameters tuned (0.2-0.38%), which makes it attractive at small scale where
every parameter counts.

## Applicability to Rebar

- Train with organ dropout: randomly withhold the organ mount (or its spans) on a fraction of steps,
  exactly like M1's stochastic cap. At inference mount it. This should make the 3.08M network able to
  use its 128-byte window plus slow state when the organ is unavailable, and avoid a model that is
  helpless without Rust.
- Train with a variable attention window around the shipped 128 bytes (e.g., sample 32-256) so the
  decoder does not overfit one window; the mechanics study warns that a fixed short window creates a
  short-context trap when the evaluation window grows.
- The contrast between the two hybrid families argues for measuring both regimes on Rebar: with the
  organ always available (extrapolation regime) and with long documents (continual-pretraining regime).

## Expected gain / risk

- Gain: potentially large recall improvement on LME multi-hop and BFCL argument chains at negligible
  parameter cost; better degradation when the organ is missing.
- Risk: organ dropout may reduce peak accuracy with the organ present; the large-hybrid numbers may not
  transfer to a 3M model with a 128-byte window, where attention covers so little that recurrence is
  already forced. That is a testable prediction: at 128 bytes the shortcut is weak, so the gain may be
  small - measure before committing.

## Open questions / contradictions

- 2612.20573's fix is a distillation (teacher-student), while 2612.21548's is a single-pass training cap.
  The cheaper M1-style cap is the one to try first at Rebar's scale.
- Whether a hard cap or a stochastic cap is better is unresolved; M1 argues stochastic matches two-pass
  in expectation at half the cost.
