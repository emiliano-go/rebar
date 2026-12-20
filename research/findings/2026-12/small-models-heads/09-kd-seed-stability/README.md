# 09 - Small-model distillation needs multi-seed evaluation; prefer progressive or rank KD

**Confidence:** high (direct multi-seed measurement, 8 KD variants, 3-6 seeds)
**Promise for Rebar:** medium (methodology; protects against false gains)

## Claim

At small-model scale, per-seed variance of distillation is comparable to or larger than the method
gaps reported in the literature. Several KD recipes have bimodal outcomes - some seeds train fine and
others collapse to near-random. Two variants that remove the full-strength KL gradient early
(progressive KD, rank KD) avoid collapse across all observed seeds, at no mean accuracy gain over the
supervised baseline. Any claimed KD gain below ~5 points is unidentifiable without multiple seeds.

## Cross-paper evidence

- **Below the Noise Floor (2608.27729)** - 740-instance healthcare API routing, 1.5B Qwen student,
  20B teacher, eight KD variants vs supervised CE:
  - per-seed std 2.8-48.7 pp, "swallowing every claimed KD gain below five points";
  - three of seven KD variants show bimodal collapse: at least 1 in 3-5 seeds below 55% while others
    are within a point or two of baseline; a fourth has elevated variance (sigma=10.5 pp);
  - distinct collapse modes: wrong-function selection (ce_KD, ce_paraphrase) and output truncation
    for reasoning_kd (model reasons but never emits a function; 0.9% accuracy);
  - only progressive_kd (delayed KD onset; sigma=2.8 pp over four seeds, 79.3-85.6) and rank_kd
    (order-only KD; sigma=3.9 pp, 77.5-84.7) avoid collapse; neither beats baseline on mean
    (-0.1 and -1.7 pp);
  - a naive cross-split +3.78 pp gain from input enrichment reverses to -2.70 pp under controlled
    within-split multi-seed re-testing.
- **Depth-MOPD (2612.28238)** - contrasts this with a distillation setting where the gain is large
  (8.2-14.5 pp over baselines, 90% gap closure); the difference is that it supervises dense
  intermediate signals rather than only hard final labels.
- **Artifact Distillation (2610.37680)** - its gains are +0.07 pooled for Haiku, measured as a mean of
  five runs with paired t statistics; the small-model bank-cleaning losses (-0.06 tablejoin, -0.067
  spatial) are of the same order as the noise floor above.

## Synthesis

KD adds a second optimization objective to an already fragile small-model training run. The failure is
not gradient noise but a bimodal basin: early KL from a randomly-initialized head can lock the model
into a degenerate mode. Delaying the KL or weakening it to a ranking signal keeps the run in the
basin where supervised learning works. Delaying is a form of curriculum; ranking is a form of
magnitude-free supervision.

## Applicability to Rebar

- Adopt a 3-5 seed rule for any distillation/adaptation change; report per-seed spread, not just mean.
- Prefer progressive KD (start with CE, add KD after N steps) or rank KD (match teacher ordering only)
  as defaults. They are cheap and they avoid collapse.
- Watch for the output-truncation mode: a reasoning-heavy model that never emits the tool call has
  ~0 accuracy but looks fluent. Add a "did it commit to an answer" metric, not only accuracy.
- Any cross-split comparison (e.g. enrich the input with organ output) must be re-tested within-split.

## Expected gain / risk

- Gain: avoids a costly collapse; no accuracy loss in expectation.
- Risk: the study is one task (API routing) and one student size; the collapse rate may differ for
  byte-level LMs. But the multi-seed rule is scale-free.

## Open questions
- Does rank KD help when the teacher and student tokenizers differ (see finding 10)?
- Is the bimodal collapse related to the tool-calling head's initialization (the paper suggests early KL
  interacting with the randomly-initialized ranking head)?
