# 04 - Sliding-window attention is the baseline every linear-attention claim must beat

**Confidence:** high (systematic comparison across many base models and tasks, plus two independent hybrid studies)
**Promise for Rebar:** high - it is the cheapest possible long-context policy and Rebar already ships a 128-byte window.

## Claim

Retrofitted linear attention is usually evaluated against full attention or against itself, not against
the simplest KV policy: sliding-window attention with a few attention sinks. When compared properly,
SWA+sinks matches or beats most retrofitted linear-attention models on downstream tasks with no training
at all, and is 2-10x better on long-context retrieval. The window mechanism and the recurrent mechanism
fail in different regimes: the window is exact within its span and useless outside it, while the state is
approximate everywhere and interference-limited. At small scale the window is the better default, and a
hybrid should be justified by a measured long-context gain, not by the label "linear".

## Cross-paper evidence

- **Sliding-window beats linear attention (2608.28444)** - SWA with 4 sinks and window 64, applied to
  existing LLMs, obtains the best average downstream score in 9 of 11 cases against retrofitted linear
  models (LoLCATs, Liger-GLA, SUPRA, Hedgehog, MOHAWK, QRWKV6); it recovers 93.2% of MMLU and 99.0% of
  the average. On Needle-in-a-Haystack and BABILong it is "2 to 10 times higher than linear attention".
  On S-NIAH-3 at 4K it recovers 17.2-23% of full-attention accuracy, where LoLCATs reaches at most 5.8%
  and Liger-GLA 0.8%; on BABILong at 4K, 15% vs 3%. Caveats from the same paper: SWA at window 64
  collapses on GSM8K, and window 512 is the best average for generative tasks.
- **Mechanics of Long-Context Hybrid Models (2610.10114)** - a "Seesaw Effect": linear-attention
  hybrids benefit more from long-context continual pretraining, while SWA hybrids perform better under
  length extrapolation. SWA hybrids exhibit a "Short-Context Learning Trap", "Short-Window Weariness" and
  "Long-Window Laziness" and need extended windows during continual pretraining. The paper's sliding-window
  linear attention variant reaches 16x training-free extrapolation with 100% NIAH-SK1 at 64k.
- **Attention Spoils Recurrence (2612.21548)** - capping attention at W=256 collapses distant recall to
  3.1%-15.6% in large hybrids; the window, not the recurrence, is what carries exact recall in the
  default configuration.

## Synthesis

The "linear attention is more efficient" argument is about memory and FLOPs, but the comparison that
matters for quality is against a window of the same memory budget. A window of W tokens stores W KV
entries and is exact inside them; a recurrent state of the same bytes stores a lossy summary of all
history. For tasks whose evidence is local, the window wins outright; for tasks whose evidence is far,
neither works without an explicit store or a learned long-context recipe. The honest taxonomy is:
window for exact-near, state for global-approximate, archive for exact-far.

## Applicability to Rebar

- Rebar already has the window (128 bytes shipped, 2,048 long profile) and the archive. This finding
  says that is the right shape: do not replace the window with a recurrent mixer to save memory, since
  the memory saving is not the binding constraint at 3M parameters.
- If the window must grow, SWA with a few sinks is the cheap policy, and the sinks matter (they preserve
  the first tokens, which in Rebar are instruction/schema tokens).
- Any linear/recurrent layer added to Rebar must be evaluated against the same-window SWA control. The
  hybrid papers suggest a 3:1 or 4:1 linear:attention ratio is reasonable when the goal is long-context
  pretraining, but only if the linear path is actually trained to carry load (finding 03).

## Expected gain / risk

- Gain: avoids spending parameters on a mixer that loses to a mask; keeps the exact-copy path.
- Risk: SWA alone is bad at long-range aggregation (GSM8K collapse at w=64); Rebar needs the organ for
  that, and the long profile's 2,048-byte window is still tiny for documents.

## Open questions / contradictions

- 2608.28444 evaluates retrofitted models (which were trained for full attention), so SWA has an
  advantage in needing no training. A linear model trained from scratch might beat SWA - 2610.10114's
  long-context results point that way. The fair Rebar comparison is train-from-scratch, equal budget,
  equal window memory.
