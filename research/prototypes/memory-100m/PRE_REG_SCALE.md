# Pre-registration: PLE-only from-scratch scale-up (10-20M active)

Date 21/12/26. Criteria fixed by the parent before the runs; this file records them.

## Config

- 12.53M active (d=384, L=6, H=8), byte transformer, ctx 128, batch 32 x 128 = 4096
  tokens/step, 600 steps, AdamW 3e-4 OneCycle, 2 seeds.
- 2^20 n-gram buckets, 2 orders (2,3), top-8 continuations, PLE width 16, **scalar** gate.
- Controls: dense at matched active parameters (2 seeds), dense2x at 21.4M active
  (2 seeds), same tokens.
- Table bytes and FLOPs recorded separately (PLE: 67.1MB tables, 337G FLOPs/step;
  dense: 0, 308G; dense2x: 0, 526G).

## Decision

SUCCESS: PLE-only shows either
1. >= 3% heldout bpc gain vs dense (mean of 2 seeds), or
2. bpc <= dense2x mean at <= 60% of its training FLOPs.

FAILURE: neither -> close PLE training at this scale and report the frozen-trunk regime
as adaptation-only.

A mean gain inside the seed spread is noise. Pointer copy stays a separate
inference-time organ and is not in the text model.
