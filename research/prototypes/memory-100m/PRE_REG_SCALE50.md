# Pre-registration: PLE-only scale-up to ~50M active

Date 21/12/26. Continues `PRE_REG_SCALE.md` under the compute-match branch. No quality
breakthrough is claimed from the 12.5M result.

## Config

- ~50M active: d=640, L=10, H=10, byte transformer, ctx 128, batch 32 x 128 = 4096
  tokens/step, **400 steps** (1.64M tokens, same for every arm), AdamW 3e-4 OneCycle.
- 2^20 n-gram buckets, 2 orders (2,3), top-8, PLE width 16, **scalar** gate.
- Arms: PLE-only, dense (active-parameter matched through MLP width), dense2x
  (2x active params, same tokens).
- Seeds: 3 for PLE and dense, 3 for dense2x if time allows; a scale with fewer than 3
  seeds is reported as INCOMPLETE, not as a verdict.
- Table bytes and FLOPs reported separately from active parameters.

## Decision

SUCCESS: with all 3 seeds, either
1. >= 3% heldout bpc gain vs dense (mean), or
2. bpc <= dense2x mean at <= 60% of its training FLOPs.

FAILURE: neither -> close PLE training at this scale and report only the 12.5M
compute-match result (2.3646 vs dense2x 2.4009 at 60% FLOPs).

Pointer copy stays out of text training (separate retrieval organ). No MoE, no Mamba.
