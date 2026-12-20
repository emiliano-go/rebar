# Experiments - Stage attribution

## E1 (executed, CPU) - two-stage ablation with matched entry

- Build a synthetic two-stage pipeline: retrieval returns k of the needed facts,
  reader answers from them. Reader accuracy depends on how many needed facts are
  present.
- Compare three arms on the same items: full pipeline, reader-only with the full
  pipeline's retrieved context, retrieval-only with a fixed oracle reader.
- Report each stage's effect with a paired interval and the interaction term
  (full - reader-only - retrieval-only + baseline).
- Decision rule: if the interaction is large relative to the main effects, a
  single-stage claim is inadmissible.

## E2 (executed, CPU) - global vs coordinate-level drift statistic

- Simulate a preference direction w and a continual update delta whose global
  cosine with w is near zero but whose coordinates have mixed signs.
- Report global cosine, per-coordinate risk share, and the effect of removing
  positive-risk coordinates on a held-out preference objective.
- Decision rule (2612.23314): global geometry alone must not be used to declare
  "no interference".

## E3 (plan) - Rebar organ windows

At each organ boundary log: input artifact hash, output artifact, token counts,
and the frozen reader's answer. Then compare organ-on vs organ-off with the same
entry artifact. Refuse comparisons where the entry artifacts differ.
